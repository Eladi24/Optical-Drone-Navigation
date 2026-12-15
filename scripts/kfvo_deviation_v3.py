#!/usr/bin/env python3
"""KF-VO v3: heading-dependent compass deviation as filter states (2026-12-15, DESIGN SET ONLY, pre-registered).

Design, pass rule and predictions: INVESTIGATION_LOG.md "Pre-registration: KF-VO v3" (approved before the run).
State [E, N, A, B, C]; VO heading error beta(h) = A + B sin h + C cos h at the compass heading h of the step's first still.
RESULT: passed, but on pre-re-centring anchors for 5 of 6 flights (fusion_tail_diag.FLIGHTS); on current anchors flight 10
gets 48% worse. Default OFF in C++ (DRONENAV_COMPASS_DEVIATION=1 opts in).
Parameters (sA, sBC, q) are fitted leave-one-flight-out; everything else is the frozen live KF-VO.

  python3 scripts/kfvo_deviation_v3.py --prepare   # fits + correctness checks, prints NO flight error
  python3 scripts/kfvo_deviation_v3.py --export-live   # after the pass: one all-flight fit for the C++ filter
  python3 scripts/kfvo_deviation_v3.py --run       # the single scored run (needs --prepare's frozen parameters)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import kfvo_bias_diag as kbd  # noqa: E402
import kfvo_uncertainty_diag as kud  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402
from heading_deviation_diag import FLIGHTS, basis, rot_err  # noqa: E402

PARAMS = cfc.OUT / "heading_deviation_v3.json"
LIVE_PARAMS = cfc.OUT / "heading_deviation_live.json"
PIECE_MAX_M, PIECE_MIN_M, HDG_TOL = 500.0, 250.0, np.radians(20)


# ------------------------------------------------------------------ parameter fit
def pieces(ctx, var):
    """Leg pieces: (rotation error, white variance, mean basis row, path position of the midpoint)."""
    S, ps, h = ctx["S"], ctx["path_s"], ctx["S"]["hdg"]
    n, out, s = ctx["n"], [], 0
    while s < n - 1:
        e, z = s + 1, np.exp(1j * h[s])
        while (e < n - 1 and ps[e + 1] - ps[s] <= PIECE_MAX_M
               and abs(np.angle(np.exp(1j * h[e]) / z)) <= HDG_TOL):
            z += np.exp(1j * h[e])
            e += 1
        dv, dg = ctx["p"][e] - ctx["p"][s], ctx["G"][e] - ctx["G"][s]
        if ps[e] - ps[s] >= PIECE_MIN_M and S["vo_ok"][s:e].mean() > 0.9 and S["gt_ok"][s:e + 1].all():
            w = np.linalg.norm(ctx["odo"][s:e], axis=1)
            row = (basis(h[s:e]) * w[:, None]).sum(0) / w.sum()
            out.append((float(rot_err(dv, dg)), float(var[s:e].sum() / (dv @ dv)), row, (ps[s] + ps[e]) / 2))
        s = e
    return out


def nll(th, flights_pieces):
    sA2, sBC2, q = np.exp(th)
    total = 0.0
    for pcs in flights_pieces:
        x, P, last = np.zeros(3), np.diag([sA2, sBC2, sBC2]), 0.0
        for r, wv, b, pos in pcs:
            P = P + q * (pos - last) * np.eye(3)
            last = pos
            Sm, inn = b @ P @ b + wv, r - b @ x
            total += 0.5 * (np.log(2 * np.pi * Sm) + inn ** 2 / Sm)
            K = P @ b / Sm
            x, P = x + K * inn, P - np.outer(K, b @ P)
    return total


def fit(flights_pieces):
    best = None
    for a0 in (3.0, 8.0):
        for q0 in (1e-7, 1e-5):
            t0 = np.log([np.radians(a0) ** 2, np.radians(8.0) ** 2, q0])
            r = minimize(nll, t0, args=(flights_pieces,), method="Nelder-Mead",
                         options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r
    sA2, sBC2, q = np.exp(best.x)
    return {"sA": float(np.sqrt(sA2)), "sBC": float(np.sqrt(sBC2)), "q": float(q)}


# ------------------------------------------------------------------ filter
def run_v3(ctx, nm, s0, q):
    """s0, q: length-3 arrays (sd in rad; variance per metre) for A, B, C. Returns positions, P_EE, [A,B,C], resets."""
    sa2, var, h = nm["sigma_a"] ** 2, cfc.step_var(ctx, nm), ctx["S"]["hdg"]
    x = np.array([*ctx["G"][0], 0.0, 0.0, 0.0])
    P = np.diag([sa2, sa2, *np.square(s0)])
    H, I5 = np.eye(5)[:2], np.eye(5)
    out, pee, consec, resets = np.empty((ctx["n"], 2)), np.empty(ctx["n"]), 0, 0
    for i in range(ctx["n"]):
        if i > 0:
            u, b = ctx["odo"][i - 1], basis(h[i - 1:i])[0]
            beta = b @ x[2:]
            c, s = np.cos(beta), np.sin(beta)
            Ru = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
            F = np.eye(5)
            F[0, 2:], F[1, 2:] = -Ru[1] * b, Ru[0] * b
            x[:2] += Ru
            P = F @ P @ F.T + np.diag([var[i - 1], var[i - 1], *(np.asarray(q) * np.linalg.norm(u))])
        z = ctx["gated"].get(i)
        if z is not None:
            r, Sm = z - x[:2], P[:2, :2] + sa2 * np.eye(2)
            if r @ np.linalg.solve(Sm, r) > cfc.CHI2_2_99:
                consec += 1
                if consec >= cfc.RECOVER_AFTER:
                    cpos, clear = cfc._recover(ctx, i, x[:2])
                    if cpos is not None:
                        x[:2], P[:2, :2] = cpos, sa2 * np.eye(2)
                        P[:2, 2:], P[2:, :2] = 0.0, 0.0
                        resets += 1
                    if clear:
                        consec = 0
            else:
                K = P @ H.T @ np.linalg.inv(Sm)
                x, P, consec = x + K @ r, (I5 - K @ H) @ P, 0
        out[i], pee[i] = x[:2], P[0, 0]
    return out, pee, x[2:].copy(), resets


def v3(ctx, nm, p, scale=1.0):
    return run_v3(ctx, nm, scale * np.array([p["sA"], p["sBC"], p["sBC"]]), np.full(3, p["q"]))


# ------------------------------------------------------------------ correctness checks (no flight error printed)
def synthetic(abc, nm, seed=0):
    """8 legs of 30 stills, 80 m steps, compass 160 / -30 deg; truth = R(beta) applied to the VO step; anchors every 4."""
    rng = np.random.default_rng(seed)
    h = np.radians(np.repeat([160.0, -30.0] * 4, 30))
    u = 80.0 * np.column_stack([np.sin(h), np.cos(h)])[:-1]
    b = basis(h[:-1]) @ abc
    d = np.column_stack([np.cos(b) * u[:, 0] - np.sin(b) * u[:, 1], np.sin(b) * u[:, 0] + np.cos(b) * u[:, 1]])
    G = np.vstack([[0, 0], np.cumsum(d, axis=0)])
    gated = {i: G[i] + rng.normal(0, nm["sigma_a"], 2) for i in range(4, len(h), 4)}
    return {"G": G, "n": len(h), "odo": u, "gated": gated,
            "S": {"hdg": h, "vo_ok": np.ones(len(h) - 1, bool), "t": 4.0 * np.arange(len(h))}}


def checks(ctxs, nm):
    zero, v1 = np.zeros(3), json.load(open(kbd.MODEL_PATH))
    d1 = max(np.abs(run_v3(c, nm, zero, zero)[0] - kbd.run_baseline(c, nm)[0]).max() for c in ctxs.values())
    d2 = max(np.abs(run_v3(c, nm, [v1["s0_rad"], 0, 0], [v1["q_rad2_per_m"], 0, 0])[0]
                    - kbd.run_kf_vo_bias(c, nm, v1)[0]).max() for c in ctxs.values())
    abc = np.radians([-4.0, -8.0, 5.0])
    syn = synthetic(abc, nm)
    out, _, est, _ = run_v3(syn, nm, np.radians([8, 8, 8]), np.full(3, 1e-9))
    two = basis(np.radians([160.0, -30.0]))
    d3 = np.degrees(np.abs(two @ est - two @ abc)).max()
    print(f"check 1  zero prior = baseline:            max diff {d1:.2e} m   {'OK' if d1 < 1e-9 else 'FAIL'}")
    print(f"check 2  A only = v1 wandering beta:       max diff {d2:.2e} m   {'OK' if d2 < 1e-6 else 'FAIL'}")
    print(f"check 3  synthetic beta at both headings:  max diff {d3:.2f} deg    {'OK' if d3 < 2 else 'FAIL'}")
    return d1 < 1e-9 and d2 < 1e-6 and d3 < 2


def prepare(ctxs, nm):
    ok = checks(ctxs, nm)
    pcs = {f: pieces(c, cfc.step_var(c, nm)) for f, c in ctxs.items()}
    par = {}
    print("\nleave-one-flight-out parameters (deg, deg, deg per sqrt(km)):")
    for f in FLIGHTS:
        par[f] = fit([pcs[g] for g in FLIGHTS if g != f])
        print(f"  {f} ({len(pcs[f])} pieces): sA {np.degrees(par[f]['sA']):5.2f}  sBC {np.degrees(par[f]['sBC']):5.2f}  "
              f"walk {np.degrees(np.sqrt(par[f]['q'] * 1000)):5.2f}")
    if not ok:
        sys.exit("a check FAILED: parameters not frozen")
    json.dump(par, open(PARAMS, "w"), indent=2)
    print(f"frozen -> {PARAMS}")


def score(ctxs, nm, par):
    def fmt(e, r):
        return (f"{e.mean():6.1f} {np.median(e):5.1f} {np.percentile(e, 90):7.1f} {100 * np.mean(e <= 100):5.1f} "
                f"{100 * np.mean(e <= r):5.1f}")
    print("flight | baseline: mean med p90 A@100 cov95 | v3: same | mean ratio | dA@100 | resets v3")
    pool, ratio, da, mech = {"b": [], "v": []}, {}, {}, []
    for f in FLIGHTS:
        c = ctxs[f]
        b = kbd.metrics(c, *kbd.run_baseline(c, nm), nm)
        o, pe, est, rs = v3(c, nm, par[f])
        v = kbd.metrics(c, o, pe, nm)
        pool["b"].append(b); pool["v"].append(v)
        ratio[f] = v[0].mean() / b[0].mean()
        da[f] = 100 * (np.mean(v[0] <= 100) - np.mean(b[0] <= 100))
        half, dbl = (kbd.metrics(c, *v3(c, nm, par[f], k)[:2], nm)[0].mean() for k in (0.5, 2.0))
        print(f"{f:>6} | {fmt(*b)} | {fmt(*v)} | {ratio[f]:.3f} | {da[f]:+5.1f} | {rs}")
        pcs = pieces(c, cfc.step_var(c, nm))
        h = np.array([np.arctan2(p[2][1], p[2][2]) for p in pcs])
        side = np.abs(np.angle(np.exp(1j * (h - h[0])))) < np.pi / 2
        cells = []
        for m in (side, ~side):
            if m.any():
                row = np.mean([p[2] for p, k in zip(pcs, m) if k], axis=0)
                cells.append(f"{np.degrees(row @ est):+.1f} vs {np.degrees(np.median([p[0] for p, k in zip(pcs, m) if k])):+.1f}")
        mech.append(f"{f:>6} | beta at flight end vs GPS median, per direction: {'; '.join(cells)} | mean with priors x0.5 {half:.1f}, x2 {dbl:.1f}")
    B, V = ([np.concatenate([m[k] for m in pool[x]]) for k in (0, 1)] for x in ("b", "v"))
    print(f"  POOL | {fmt(*B)} | {fmt(*V)}")
    print("\nreported, not gating:\n" + "\n".join(mech))
    gm = float(np.exp(np.mean(np.log(list(ratio.values())))))
    cb, cv = 100 * np.mean(B[0] <= B[1]), 100 * np.mean(V[0] <= V[1])
    wr, wa = max(ratio, key=ratio.get), min(da, key=da.get)
    rules = [(f"1 geometric mean ratio {gm:.3f} <= 0.90", gm <= 0.90),
             (f"2 worst flight mean ratio {ratio[wr]:.3f} ({wr}) <= 1.05", ratio[wr] <= 1.05),
             (f"3 worst A@100 change {da[wa]:+.1f} ({wa}) >= -3", da[wa] >= -3),
             (f"4 pooled cov95 {cv:.1f} >= baseline {cb:.1f}", cv >= cb)]
    print("\nPASS RULE")
    for t, ok in rules:
        print(f"  {'PASS' if ok else 'FAIL'}  {t}")
    print("VERDICT:", "PASS" if all(ok for _, ok in rules) else "FAIL")


def check_cpp(fl, calib, nm):
    """End to end: a live C++ `_dev` run vs this filter on that run's own anchors and live VO pairs, per still."""
    est = next(e for e in (f"split_vlad_xfeat{fp}_rc_kfvo_lvo_dev" for fp in ("", "_fp"))
               if (sof.CSV_DIR / f"video_telemetry_{e}_uavvisloc_uavvisloc_{fl}.csv").exists())
    vo_csv, sof.VO_CSV = sof.VO_CSV, "stills_vo_live_uavvisloc_{f}.csv"
    try:
        c = kud.prep_live(fl, calib, est, kbd.vdd.EST[fl][1])
    finally:
        sof.VO_CSV = vo_csv
    tel = {int(r["Frame"]): r for r in csv.DictReader(open(
        sof.CSV_DIR / f"video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv", newline=""))}
    row0 = next(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
    lat0, lng0 = float(row0["lat"]), float(row0["lon"])
    cpp = np.array([[(float(tel[int(v) - 1]["Filtered_Lng"]) - lng0) * sof.m_lng(lat0),
                     (float(tel[int(v) - 1]["Filtered_Lat"]) - lat0) * sof.M_LAT] for v in c["S"]["vid_num"]])
    py, pee, abc, rs = v3(c, nm, json.load(open(LIVE_PARAMS)))
    dev = np.linalg.norm(cpp - py, axis=1).max()
    print(f"{fl} ({est}): C++ live vs Python replay max {dev:.4f} m -> {'PASS' if dev < 1 else 'FAIL'} (< 1 m)")
    old = kbd.run_baseline(c, nm)
    for name, o in (("without deviation (replay)", old[0]), ("live C++ with deviation", cpp)):
        e = np.linalg.norm(o - c["G"], axis=1)[c["S"]["gt_ok"]]
        print(f"  {name:28s} mean {e.mean():6.1f}  median {np.median(e):5.1f}  p90 {np.percentile(e, 90):6.1f}  "
              f"A@100 {100 * np.mean(e <= 100):5.1f}%")
    print(f"  learned A, B, C (deg): {np.degrees(abc).round(1)}; resets {rs}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--export-live", action="store_true", help="fit on all six flights -> the C++ live parameters")
    g.add_argument("--check-cpp", metavar="FLIGHT", help="compare a live C++ _dev run with the Python filter")
    a = ap.parse_args()
    assert not set(FLIGHTS) & HELD_OUT
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    if a.check_cpp:
        assert a.check_cpp in FLIGHTS
        check_cpp(a.check_cpp, calib, nm)
        return
    ctxs = {f: kbd.ctx_of(f, calib) for f in FLIGHTS}
    if a.prepare:
        prepare(ctxs, nm)
    elif a.export_live:
        p = fit([pieces(c, cfc.step_var(c, nm)) for c in ctxs.values()])
        json.dump({**p, "units": "rad, rad, rad^2 per m", "flights": list(FLIGHTS),
                   "note": "kfvo_deviation_v3.py --export-live, 2026-12-15; read by the C++ live KF-VO"},
                  open(LIVE_PARAMS, "w"), indent=2)
        print(f"sA {np.degrees(p['sA']):.2f} deg, sBC {np.degrees(p['sBC']):.2f} deg, q {p['q']:.3g} -> {LIVE_PARAMS}")
    else:
        score(ctxs, nm, json.load(open(PARAMS)))


if __name__ == "__main__":
    main()
