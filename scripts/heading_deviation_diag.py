#!/usr/bin/env python3
"""Why flight 10 regresses under KF-VO + heading bias: is the VO rotation error a function of HEADING? (2026-12-15)

DESIGN SET ONLY (UAV-VisLoc flights with a real compass: 01 03 04 06 08 10); report only, uses GPS, adopts nothing.
kfvo_bias_diag.py models the VO heading error as ONE slowly wandering bias beta. Flight 10 got ~25% worse. Here:
  --legs    per survey leg: VO-vs-GPS rotation error, crab, and (where every pair between two legs registered) the jump of
            "compass minus image-integrated yaw" across the turn. That jump uses no GPS: if it matches the jump of the
            rotation error, the compass is what changes with heading.
  default   model beta(h) = A + B sin h + C cos h (h = compass heading, classic compass deviation) fitted to each flight
            WITH GPS, i.e. an in-sample ORACLE, applied to the VO steps of the unchanged KF-VO. Compared with the
            baseline, the v1 wandering beta, and an oracle constant. It shows the model's potential; it is not a result,
            and not a strict bound either (the adaptive v1 beats it on 01).
Two-direction surveys sample only two headings, so A, B, C are not separately identifiable (small ridge on B, C); only the
values at the flown headings mean anything.

  python3 scripts/heading_deviation_diag.py [--legs]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import kfvo_bias_diag as kbd  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402

FLIGHTS = ("01", "03", "04", "06", "08", "10")
LEG_TOL_DEG, LEG_MIN = 20, 6
ROT_SIGN = -1.0   # image Rot_Deg vs compass change: in-leg correlation is negative on all six flights


def wrap(a):
    return (np.asarray(a) + 180) % 360 - 180


def circ_mean_deg(a):
    return float(np.degrees(np.angle(np.exp(1j * np.radians(a)).mean())))


def rot_err(u, d):
    """Signed angle (rad) from VO step u to GPS step d, world E/N, counter-clockwise."""
    return np.arctan2(u[..., 0] * d[..., 1] - u[..., 1] * d[..., 0], (u * d).sum(-1))


def legs_report(fl, calib):
    ctx = kbd.ctx_of(fl, calib)
    S, n, u = ctx["S"], ctx["n"], ctx["odo"]
    d, phi = np.diff(ctx["G"], axis=0), np.degrees(S["hdg"])
    good = S["vo_ok"] & S["gt_ok"][:-1] & S["gt_ok"][1:]
    idx, rot = {v: i for i, v in enumerate(S["num"])}, np.full(n - 1, np.nan)
    for r in csv.DictReader(open(sof.CSV_DIR / sof.VO_CSV.format(f=fl), newline="")):
        if r["From_Num"].startswith("#") or not r["Rot_Deg"]:
            continue
        i = idx[int(r["From_Num"])]
        if idx.get(int(r["To_Num"])) == i + 1 and S["vo_ok"][i]:
            rot[i] = ROT_SIGN * float(r["Rot_Deg"])
    course = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    print(f"\n{fl}:  stills     course  compass    crab | rotErr | across the turn: compass-image yaw jump / rotErr jump")
    s, prev = 0, None
    while s < n - 1:
        e = s + 1
        while e < n - 1 and abs(wrap(course[e] - course[s])) < LEG_TOL_DEG:
            e += 1
        sel = np.arange(s, e)[good[s:e]]
        if e - s >= LEG_MIN and len(sel) >= 5:
            re = float(np.degrees(rot_err(u[sel].sum(0), d[sel].sum(0))))
            c, h, t = circ_mean_deg(course[sel]), circ_mean_deg(phi[sel]), ""
            if prev is not None and np.isfinite(rot[prev[0]:e]).all():
                diff = phi[prev[0]:e + 1] - np.concatenate([[0], np.cumsum(rot[prev[0]:e])])
                jump = wrap(circ_mean_deg(diff[s - prev[0]:]) - circ_mean_deg(diff[:prev[1] - prev[0]]))
                t = f"{jump:+6.1f} / {re - prev[2]:+6.1f}"
            print(f"  {s:4d}-{e:<4d} {c:8.1f} {h:8.1f} {wrap(h - c):+7.1f} | {re:+6.1f} | {t}")
            prev = (s, e, re)
        s = e


def basis(h):
    return np.column_stack([np.ones(len(h)), np.sin(h), np.cos(h)])


def fit_oracle(ctx):
    """(constant, deviation) coefficient vectors, path-length weighted, fitted with GPS."""
    S, u, d = ctx["S"], ctx["odo"], np.diff(ctx["G"], axis=0)
    a, w = rot_err(u, d), np.linalg.norm(u, axis=1)
    m = (S["vo_ok"] & S["gt_ok"][:-1] & S["gt_ok"][1:] & (w > 5) & (np.linalg.norm(d, axis=1) > 5)
         & (np.abs(a) < np.radians(60)))
    a, w, A = a[m], w[m], basis(S["hdg"][:-1])[m]
    th = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag([0, 1e-2, 1e-2]) * w.sum(), A.T @ (w * a))
    return np.array([np.average(a, weights=w), 0.0, 0.0]), th


def ctx_rotated(fl, calib, th):
    """The flight's context with every VO step rotated by beta(h) = basis(h) @ th."""
    orig = sof.predict_steps

    def rotated(S, *args, **kw):
        o, b = orig(S, *args, **kw), basis(S["hdg"][:-1]) @ th
        c, s = np.cos(b), np.sin(b)
        return np.column_stack([c * o[:, 0] - s * o[:, 1], s * o[:, 0] + c * o[:, 1]])
    sof.predict_steps = rotated
    try:
        return kbd.ctx_of(fl, calib)
    finally:
        sof.predict_steps = orig


def fmt(e):
    return f"{e.mean():6.1f} {np.median(e):5.1f} {np.percentile(e, 90):7.1f} {100 * np.mean(e <= 100):4.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legs", action="store_true")
    a = ap.parse_args()
    assert not set(FLIGHTS) & HELD_OUT
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    if a.legs:
        for fl in FLIGHTS:
            legs_report(fl, calib)
        return
    v1, pool = json.load(open(kbd.MODEL_PATH)), [[], [], [], []]

    def rms(ctx):
        return np.degrees(np.sqrt(np.nanmean(kbd.rotation_series(ctx)[0] ** 2)))
    print("rotErr RMS per 500 m stretch (deg): raw, minus constant, minus beta(h); then mean/median/p90/A@100 of\n"
          "baseline | v1 wandering beta | ORACLE constant | ORACLE beta(h)")
    for fl in FLIGHTS:
        ctx = kbd.ctx_of(fl, calib)
        oracle = [ctx_rotated(fl, calib, th) for th in fit_oracle(ctx)]
        runs = [(ctx, kbd.run_baseline(ctx, nm)), (ctx, kbd.run_kf_vo_bias(ctx, nm, v1))]
        runs += [(c, kbd.run_baseline(c, nm)) for c in oracle]
        errs = [kbd.metrics(c, *r, nm)[0] for c, r in runs]
        for p, e in zip(pool, errs):
            p.append(e)
        print(f"{fl:>4} | " + " ".join(f"{rms(c):5.1f}" for c in (ctx, *oracle)) + " | " + " | ".join(map(fmt, errs)))
    print(f"POOL | {'':17} | " + " | ".join(fmt(np.concatenate(p)) for p in pool))


if __name__ == "__main__":
    main()
