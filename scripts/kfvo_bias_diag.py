#!/usr/bin/env python3
"""KF-VO with a VO heading-bias state (fix (b), 2026-12-14, DESIGN SET ONLY; Python experiment, nothing adopted here).

Why: scripts/vo_drift_calibration_diag.py showed VO dead-reckoning drift grows ~L^0.8 while KF-VO's P grows ~sqrt(L)
(1 km coverage95 51%). Over 500 m stretches the VO-vs-GPS ROTATION error is a persistent per-flight bias (UAV-VisLoc
lag-1 correlation +0.5..+0.93, per-flight means -8..+3 deg), while the SCALE error is not persistent (lag-1 ~0). A
heading bias beta makes the true step R(beta) u: unmodelled, it bends the dead-reckoned track (5 deg ~ 87 m/km).

Model (EKF, state [E, N, beta]):
  predict  p += R(beta) u;  F = [[1,0,dRu/dbeta],[0,1,.],[0,0,1]];  P = F P F' + diag(var_step, var_step, q * |u|)
  update   anchor z (>= 16 inliers) observes p only (H = [I 0]); same chi-square gate 9.21, same recovery-to-consensus
           after 3 consecutive rejections (a reset re-centres p, resets P_pp = sigma_a^2, zeroes the p-beta cross terms and
           KEEPS beta and its variance).
  var_step = the frozen noise model incl. the blind-start bound (cfc.step_var); sigma_a frozen.
beta's two parameters come from a local-level model fitted by maximum likelihood on the noise-model flights ONLY
(FIT = 01 03 04 08 10 av1 av2): per 500 m stretch (>90% ok VO pairs, trusted GT) the rotation error r_k = beta_k + w_k,
beta a random walk with variance q per metre of path, w white; beta_0 ~ N(0, s0^2), s0 = RMS of the FIT per-flight mean
rotation errors. Frozen to Images/causal_fusion/heading_bias_model.json before any filter run. OUT = 06 av3 av4 av5 av6
(design flights outside the fit) is the check.

Reported per flight, baseline KF-VO (current default, blind-start bound on) vs KF-VO+beta: mean / median / p90 error,
A@100, coverage95 of the filter's own 95% radius r95 = sqrt(5.991 (P_E + sigma_a^2)), and av6's last quarter.

PREDICTIONS (written 2026-12-14 before the first filter run):
  P1  coverage95 rises on the pooled design set (baseline well below 95%) toward 90%, because P now grows with distance.
  P2  error improves most on drift-heavy, anchor-poor stretches (01, 08, av1, av6 last quarter); median changes little
      (<= 2 m) on anchor-rich flights (03, 04, av2, av5).
  P3  pooled design mean improves by >= 5%; no flight's mean worse by more than 5%.
  v2 (--v2, declared after v1 failed P3 on flight 10): the white rotation noise per stretch comes from the frozen VO
  noise model instead of the ML fit (v1 put it at 0, letting beta chase noise); only the walk q is fitted. Same rule:
  pooled mean >= 5% better AND no flight's mean worse by more than 5%. Prediction: a slower walk; 10 back within 5%
  of baseline; 01/08 keep most of their gain.
  Likeliest failure: a larger P widens the gate and admits decoys (av3/av1-style), raising p90 on some flights.

  python3 scripts/kfvo_bias_diag.py [--refit]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import kfvo_uncertainty_diag as kud  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
import vo_drift_calibration_diag as vdd  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402

MODEL_PATH = cfc.OUT / "heading_bias_model.json"
MODEL_V2_PATH = cfc.OUT / "heading_bias_model_v2.json"
WIN_M = 500.0


def ctx_of(fl, calib):
    est, win = vdd.EST[fl]
    if est is None:
        est = kud.fresh_estimator(fl)
    return kud.prep_live(fl, calib, est, win)


def rotation_series(ctx, var=None):
    """Per consecutive WIN_M stretch of dead-reckoned path: rotation error (rad, GPS vs VO displacement; NaN if the
    stretch has <= 90% ok VO pairs or untrusted GT) and its path length."""
    ps, ok, g = ctx["path_s"], ctx["S"]["vo_ok"], ctx["S"]["gt_ok"]
    r, ln, wv, s = [], [], [], 0
    cv = None if var is None else np.concatenate([[0.0], np.cumsum(var)])
    while True:
        e = int(np.searchsorted(ps, ps[s] + WIN_M))
        if e >= ctx["n"]:
            break
        dv, dg = ctx["p"][e] - ctx["p"][s], ctx["G"][e] - ctx["G"][s]
        good = g[s:e + 1].all() and ok[s:e].mean() > 0.9
        r.append(np.arctan2(dv[0] * dg[1] - dv[1] * dg[0], dv @ dg) if good else np.nan)
        ln.append(ps[e] - ps[s])
        # white rotation noise of this stretch implied by the frozen per-step VO noise: lateral sd / length
        wv.append(np.nan if cv is None else (cv[e] - cv[s]) / max(np.linalg.norm(dv), 1.0) ** 2)
        s = e
    if var is None:
        return np.array(r), np.array(ln)
    return np.array(r), np.array(ln), np.array(wv)


def local_level_nll(series, q, sw2, s02):
    """Negative log-likelihood of r_k = b_k + w_k, b_{k+1} = b_k + N(0, q * len_k), b_0 ~ N(0, s02)."""
    nll = 0.0
    for r, ln in series:
        b, v = 0.0, s02
        for k in range(len(r)):
            if k > 0:
                v += q * ln[k - 1]
            if np.isnan(r[k]):
                continue
            S = v + sw2
            inn = r[k] - b
            nll += 0.5 * (np.log(2 * np.pi * S) + inn ** 2 / S)
            K = v / S
            b += K * inn
            v *= (1 - K)
    return nll


def fit_model_v2(calib, nm):
    """Variant v2 (declared 2026-12-14 after v1 failed on flight 10): the white rotation noise per stretch is NOT fitted
    (v1's ML put it at 0, a boundary solution) but taken from the frozen VO noise model; only the walk q is fitted."""
    series, means, wvs = [], [], []
    for fl in vdd.FIT:
        ctx = ctx_of(fl, calib)
        r, ln, wv = rotation_series(ctx, cfc.step_var(ctx, nm))
        series.append((r, ln)); means.append(np.nanmean(r)); wvs += list(wv[~np.isnan(r)])
    s02, sw2 = float(np.mean(np.square(means))), float(np.median(wvs))
    res = minimize(lambda th: local_level_nll(series, np.exp(th[0]), sw2, s02), x0=np.log([1e-6]),
                   method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8})
    m = {"s0_rad": float(np.sqrt(s02)), "q_rad2_per_m": float(np.exp(res.x[0])), "sw_rad": float(np.sqrt(sw2)),
         "win_m": WIN_M, "flights": list(vdd.FIT), "variant": "v2: white noise fixed from the VO noise model",
         "note": "kfvo_bias_diag.py --v2, frozen 2026-12-14 before its filter run"}
    json.dump(m, open(MODEL_V2_PATH, "w"), indent=2)
    return m


def fit_model(calib):
    series, means = [], []
    for fl in vdd.FIT:
        r, ln = rotation_series(ctx_of(fl, calib))
        series.append((r, ln))
        means.append(np.nanmean(r))
    s02 = float(np.mean(np.square(means)))
    res = minimize(lambda th: local_level_nll(series, np.exp(th[0]), np.exp(th[1]), s02),
                   x0=np.log([1e-6, 1e-3]), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8})
    q, sw2 = np.exp(res.x)
    m = {"s0_rad": float(np.sqrt(s02)), "q_rad2_per_m": float(q), "sw_rad": float(np.sqrt(sw2)),
         "win_m": WIN_M, "flights": list(vdd.FIT),
         "note": "kfvo_bias_diag.py local-level ML fit, frozen 2026-12-14 before any filter run"}
    json.dump(m, open(MODEL_PATH, "w"), indent=2)
    return m


def run_kf_vo_bias(ctx, nm, bm):
    """cfc.run_kf_vo with the extra heading-bias state. Returns (positions, P_EE per still)."""
    sa2 = nm["sigma_a"] ** 2
    var = cfc.step_var(ctx, nm)
    n = ctx["n"]
    x = np.array([*ctx["G"][0], 0.0])
    P = np.diag([sa2, sa2, bm["s0_rad"] ** 2])
    out, pee, consec = np.empty((n, 2)), np.empty(n), 0
    H = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    for i in range(n):
        if i > 0:
            u = ctx["odo"][i - 1]
            c, s = np.cos(x[2]), np.sin(x[2])
            Ru = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
            F = np.eye(3)
            F[0, 2], F[1, 2] = -Ru[1], Ru[0]          # d(R(b) u)/db = J R(b) u, J = [[0,-1],[1,0]]
            x[:2] += Ru
            P = F @ P @ F.T + np.diag([var[i - 1], var[i - 1], bm["q_rad2_per_m"] * np.linalg.norm(u)])
        z = ctx["gated"].get(i)
        if z is not None:
            r = z - x[:2]
            Sm = P[:2, :2] + sa2 * np.eye(2)
            if r @ np.linalg.solve(Sm, r) > cfc.CHI2_2_99:
                consec += 1
                if consec >= cfc.RECOVER_AFTER:
                    cpos, clear = cfc._recover(ctx, i, x[:2])
                    if cpos is not None:
                        x[:2] = cpos
                        P[:2, :2] = sa2 * np.eye(2)
                        P[:2, 2] = P[2, :2] = 0.0
                    if clear:
                        consec = 0
            else:
                K = P @ H.T @ np.linalg.inv(Sm)
                x = x + K @ r
                P = (np.eye(3) - K @ H) @ P
                consec = 0
        out[i] = x[:2]
        pee[i] = P[0, 0]
    return out, pee


def run_baseline(ctx, nm):
    """cfc.run_kf_vo (identical output, asserted) plus P_EE per still, for the coverage metric."""
    sa2 = nm["sigma_a"] ** 2
    var = cfc.step_var(ctx, nm)
    x, P = ctx["G"][0].copy(), sa2 * np.eye(2)
    out, pee, consec = np.empty((ctx["n"], 2)), np.empty(ctx["n"]), 0
    for i in range(ctx["n"]):
        if i > 0:
            x = x + ctx["odo"][i - 1]; P = P + var[i - 1] * np.eye(2)
        z = ctx["gated"].get(i)
        if z is not None:
            r = z - x
            Sm = P + sa2 * np.eye(2)
            if r @ np.linalg.solve(Sm, r) > cfc.CHI2_2_99:
                consec += 1
                if consec >= cfc.RECOVER_AFTER:
                    c, clear = cfc._recover(ctx, i, x)
                    if c is not None:
                        x, P = c.copy(), sa2 * np.eye(2)
                    if clear:
                        consec = 0
            else:
                K = P @ np.linalg.inv(Sm)
                x = x + K @ r; P = (np.eye(2) - K) @ P; consec = 0
        out[i] = x
        pee[i] = P[0, 0]
    return out, pee


def metrics(ctx, out, pee, nm, sel=None):
    g = ctx["S"]["gt_ok"].copy()
    if sel is not None:
        g &= sel
    e = np.linalg.norm(out - ctx["G"], axis=1)[g]
    r95 = np.sqrt(5.991 * (pee[g] + nm["sigma_a"] ** 2))
    return e, r95


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refit", action="store_true", help="refit the heading-bias model (overwrites the frozen file)")
    ap.add_argument("--v2", action="store_true", help="variant v2: white noise fixed from the VO noise model")
    a = ap.parse_args()
    assert not (set(vdd.FIT + vdd.OUT) & HELD_OUT)
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    if a.v2:
        bm = fit_model_v2(calib, nm) if (a.refit or not MODEL_V2_PATH.exists()) else json.load(open(MODEL_V2_PATH))
    else:
        bm = fit_model(calib) if (a.refit or not MODEL_PATH.exists()) else json.load(open(MODEL_PATH))
    print(f"heading-bias model: s0 {np.degrees(bm['s0_rad']):.2f} deg, random walk "
          f"{np.degrees(np.sqrt(bm['q_rad2_per_m'] * 1000)):.2f} deg per sqrt(km), white {np.degrees(bm['sw_rad']):.2f} "
          f"deg per {WIN_M:.0f} m stretch")

    def fmt(e, r95):
        return (f"{e.mean():7.1f} {np.median(e):6.1f} {np.percentile(e, 90):7.1f} {100 * np.mean(e <= 100):5.1f}"
                f" {100 * np.mean(e <= r95):5.1f}")

    print("\nflight | baseline KF-VO: mean  med    p90  A@100 cov95 | KF-VO + heading bias: mean  med    p90  A@100 cov95")
    pool = {"b": ([], []), "h": ([], [])}
    for set_name, flights in (("FIT", vdd.FIT), ("OUT", vdd.OUT)):
        for fl in flights:
            ctx = ctx_of(fl, calib)
            ob, pb = run_baseline(ctx, nm)
            ref, _ = cfc.run_kf_vo(ctx, nm)
            assert np.allclose(ob, ref, atol=1e-9)
            oh, ph = run_kf_vo_bias(ctx, nm, bm)
            eb, rb = metrics(ctx, ob, pb, nm)
            eh, rh = metrics(ctx, oh, ph, nm)
            for k, (e, r) in (("b", (eb, rb)), ("h", (eh, rh))):
                pool[k][0].append(e); pool[k][1].append(r)
            print(f"{set_name} {fl:>4} | {fmt(eb, rb)} | {fmt(eh, rh)}")
            if fl == "av6":
                q = np.arange(ctx["n"]) >= int(0.75 * ctx["n"])
                print(f"   av6 last quarter | {fmt(*metrics(ctx, ob, pb, nm, q))} | {fmt(*metrics(ctx, oh, ph, nm, q))}")
    eb, rb = (np.concatenate(v) for v in pool["b"])
    eh, rh = (np.concatenate(v) for v in pool["h"])
    print(f"POOLED    | {fmt(eb, rb)} | {fmt(eh, rh)}")


if __name__ == "__main__":
    main()
