#!/usr/bin/env python3
"""VO drift vs KF-VO's covariance: is P honest over anchor-free stretches? (2026-12-14, DESIGN SET ONLY; report only)

Why: av6's last-quarter tail (INVESTIGATION_LOG "av6 last-quarter tail diagnosis") was anchor starvation -> VO
dead-reckoning drift (+71 m of the +100 m climb) while P stayed small, so the gate accepted wrong fixes near the
drifted estimate and the sqrtP flag saw nothing. KF-VO grows P by var_i = (k*u_i)^2 + s0^2 per VO step (u = step
length), with (k, s0) fitted on SINGLE steps (causal_fusion_compare.phase_a). Summing per-step variances assumes the step
errors are INDEPENDENT: then dead-reckoning drift grows like sqrt(distance). A systematic per-flight error (scale or
heading bias, e.g. av1's slow rotation bias) makes drift grow like distance, and P would fall further behind the longer
the stretch.

Measurement (no filter, no anchors): for every start still s and path length L (metres of DEAD-RECKONED odometry, never
GPS), take the first still e with path_s[e] - path_s[s] >= L and compare
    actual drift  D = |(p[e] - p[s]) - (G[e] - G[s])|      (open-loop VO displacement error vs GPS)
    model         V = sum(var[s:e])                         (per-axis variance KF-VO would add over the same steps)
Per L, pooled and per flight: coverage95 = share with D^2 <= 5.991 V (2-dof chi-square 95%; calibrated -> 95%), and
k95 = sqrt(q95(D^2 / V) / 5.991), the factor sigma would need for 95% coverage (calibrated -> 1). Also the growth
exponent of median D vs L (log-log slope; independent errors -> ~0.5, bias -> ~1). Windows touching GT-excluded stills
(06 frames 92-183) are dropped. Inputs = the live configuration (causal pre-first-ok rule, frozen calibration and noise
model). Held-out flights are refused.

Sets: FIT = the 7 flights the noise model was fitted on (01 03 04 08 10 av1 av2); OUT = design flights not used in the
fit (06 av3 av4 av5 av6).

PREDICTIONS (written before the first run, 2026-12-14):
  P1  single step: coverage95 ~95% on FIT (it was fitted there); OUT similar.
  P2  coverage falls with L: at L = 1000 m pooled coverage95 < 70% and k95 > 2.
  P3  growth exponent of median D between 0.8 and 1.0 (bias-dominated), not 0.5.
  If instead coverage95 stays >= 90% at every L, P's drift model is honest and the "I'm lost" signal must come from
  the anchor side (rejection streaks / runner-up ratio), not from recalibrating VO noise.

  python3 scripts/vo_drift_calibration_diag.py [--flights 01,03,...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import kfvo_uncertainty_diag as kud  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import FLIGHTS, HELD_OUT  # noqa: E402

FIT = ("01", "03", "04", "08", "10", "av1", "av2")
OUT = ("06", "av3", "av4", "av5", "av6")
EST = {**{f: FLIGHTS[f] for f in FIT},
       "06": ("split_vlad_xfeat_fp", {"half": 10}),
       "av3": ("split_vlad_xfeat_fp_rc_kfvo", {"half_m": 870.0}),
       "av4": ("split_vlad_xfeat_fp_rc_kfvo", {"half_m": 870.0}),
       "av5": (None, {"half_m": 870.0}), "av6": (None, {"half_m": 870.0})}
LENGTHS = (100, 250, 500, 1000, 2000)
CHI2_95 = 5.991


def windows(ctx, var, L):
    """(D, V, s, e) for every start s whose window reaches path length L with trusted GT throughout."""
    ps, n = ctx["path_s"], ctx["n"]
    cv = np.concatenate([[0.0], np.cumsum(var)])
    ends = np.searchsorted(ps, ps + L, side="left")
    ok = ctx["S"]["gt_ok"]
    bad_cum = np.concatenate([[0], np.cumsum(~ok)])
    D, V = [], []
    for s in range(n):
        e = ends[s]
        if e >= n or bad_cum[e + 1] - bad_cum[s] > 0:
            continue
        d = (ctx["p"][e] - ctx["p"][s]) - (ctx["G"][e] - ctx["G"][s])
        D.append(float(np.linalg.norm(d))); V.append(float(cv[e] - cv[s]))
    return np.array(D), np.array(V)


def single_steps(ctx, var):
    d = ctx["odo"] - np.diff(ctx["G"], axis=0)
    ok = ctx["S"]["gt_ok"][:-1] & ctx["S"]["gt_ok"][1:]
    return np.linalg.norm(d, axis=1)[ok], var[ok]


def summarize(D, V):
    if len(D) == 0:
        return None
    r = D ** 2 / V
    return {"n": len(D), "cov": float(np.mean(r <= CHI2_95)), "k95": float(np.sqrt(np.quantile(r, 0.95) / CHI2_95)),
            "medD": float(np.median(D)), "medSig": float(np.median(np.sqrt(V)))}


def row(name, s):
    if s is None:
        return f"  {name:>8}      -"
    return (f"  {name:>8} {s['n']:6d}  {100 * s['cov']:5.1f}%  {s['k95']:6.2f}  "
            f"{s['medD']:8.1f}  {s['medSig']:8.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flights", default=",".join(FIT + OUT))
    a = ap.parse_args()
    flights = a.flights.split(",")
    if set(flights) & HELD_OUT:
        sys.exit(f"held-out flights refused: {sorted(set(flights) & HELD_OUT)}")
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))

    res = {}   # fl -> {"step": (D,V), L: (D,V)}
    for fl in flights:
        est, win = EST[fl]
        if est is None:
            est = kud.fresh_estimator(fl)
        ctx = kud.prep_live(fl, calib, est, win)
        var = cfc.step_var(ctx, nm)
        res[fl] = {"step": single_steps(ctx, var), **{L: windows(ctx, var, L) for L in LENGTHS},
                   "steplen": float(np.median(np.linalg.norm(ctx["odo"], axis=1)))}

    def pool(sel, key):
        parts = [res[f][key] for f in sel if f in res]
        if not parts:
            return None
        return summarize(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))

    hdr = "             n    cov95     k95     med D   med sig   (metres; cov95 calibrated = 95%, k95 calibrated = 1)"
    print("median VO step length per flight (m): " +
          ", ".join(f"{f} {res[f]['steplen']:.1f}" for f in res))
    for label, sel in (("FIT", FIT), ("OUT", OUT), ("ALL", FIT + OUT)):
        print(f"\n=== {label} pooled ===\n  horizon " + hdr)
        print(row("1 step", pool(sel, "step")))
        for L in LENGTHS:
            print(row(f"{L} m", pool(sel, L)))
    print("\n=== per flight: coverage95 % / k95 at each horizon ===")
    print("  flight   1 step       " + "".join(f"{L:>14} m" for L in LENGTHS))
    for fl in res:
        cells = [summarize(*res[fl]["step"])] + [summarize(*res[fl][L]) for L in LENGTHS]
        print(f"  {fl:>6}  " + "".join(f"{'-':>16}" if c is None else f"{100 * c['cov']:7.1f}/{c['k95']:6.2f}  "
                                         for c in cells))
    print("\n=== growth exponent: log-log slope of median D vs L (independent steps ~0.5, bias ~1) ===")
    for label, sel in (("FIT", FIT), ("OUT", OUT), ("ALL", FIT + OUT)):
        pts = [(L, pool(sel, L)) for L in LENGTHS]
        pts = [(L, s["medD"], s["medSig"]) for L, s in pts if s is not None and s["n"] >= 20]
        if len(pts) >= 2:
            x = np.log([p[0] for p in pts])
            slope_d = np.polyfit(x, np.log([p[1] for p in pts]), 1)[0]
            slope_s = np.polyfit(x, np.log([p[2] for p in pts]), 1)[0]
            print(f"  {label}: actual drift {slope_d:.2f}   model sigma {slope_s:.2f}")


if __name__ == "__main__":
    main()
