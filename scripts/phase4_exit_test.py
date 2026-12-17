#!/usr/bin/env python3
"""Phase 4 EXIT TEST on the sealed AerialVL pair av7 + av8 (PRE-REGISTERED 2026-12-17; committed before either run).

Data: av7 = short_trajtr/2023-03-18-16-43-16, av8 = long_trajtr/2023-03-18-12-47-05. Sealed from download (2026-12-14/15)
until the user opened them on 2026-12-17; no design decision has used them. One look: run once, record, never re-tune on it.

System under test: the live C++ pipeline at its defaults (`./build/Main split_vlad_xfeat d uavvisloc_av7|av8`):
split_vlad_xfeat + re-centring (+ footprint crops if the footprint is < 225 m), live stills VO, KF-VO with the blind-start
bound, compass deviation OFF (AerialVL has no compass), and the clear-evidence UNCERTAIN flag (a9838a8). Scored on the C++
telemetry itself (Filtered_Lat/Lng, Track_State, R95_M): the causal live output is the headline metric.

Exit criterion (user decisions 2026-12-01 and 2026-12-17), POOLED over both sequences' stills:
  (A1) live median error <= 30 m          (A2) live A@100 >= 90 %
  (F1) flag coverage: share of TRACKING stills with error <= R95_M >= 90 %
  (F2) flag recall: share of stills with error > 100 m that are UNCERTAIN >= 85 %  (needs >= 20 such stills)
  (F3) UNCERTAIN share of all stills <= 50 %
  PASS = A1, A2, F1, F2, F3.  FAIL = any of A1, A2, F1, F3 fails, or F2 fails with >= 20 stills > 100 m.
  INCONCLUSIVE = everything else passes but fewer than 20 stills exceed 100 m (recall untestable): Phase 4 is then NOT
  complete on this pair.
Validity (else the look is VOID, not scored): (a) the Python KF-VO replay on each run's own anchors and live VO log equals
the C++ Filtered track (< 1 m); (b) the Python flag replay (scripts/clear_evidence_flag_design.py) equals the C++ Sqrt_Pc_M
(<= 1e-3 m) and Track_State (0 mismatches); (c) 0 label timestamp inversions.
Reported, not tested: per sequence; flight-mean flag numbers; mean / p90 / A@20 / A@50; precision; resets.

  python3 scripts/phase4_exit_test.py            # needs both live runs
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import clear_evidence_flag_design as d  # noqa: E402
import kfvo_uncertainty_diag as kud  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402

EXIT_PAIR = ("av7", "av8")
WIN = {"half_m": 870.0}


def one(fl, calib, nm):
    est = kud.fresh_estimator(fl)
    ctx = d.load_ctx(fl, calib, est, WIN)
    tel = d.telemetry(fl, est)
    rows = [tel[int(v) - 1] for v in ctx["S"]["vid_num"]]
    if "Track_State" not in rows[0]:
        raise SystemExit(f"{fl}: telemetry lacks the flag columns (run predates a9838a8)")
    cpp = d.cpp_positions(ctx, tel)
    out, P, Pc = d.run_with_pc(ctx, nm, d.runner_up_ratio(ctx, tel))
    ref, st = cfc.run_kf_vo(ctx, nm)
    assert np.allclose(out, ref, atol=1e-9)
    c_unc = np.array([r["Track_State"] == "UNCERTAIN" for r in rows])
    c_spc = np.array([float(r["Sqrt_Pc_M"]) for r in rows])
    c_r95 = np.array([float(r["R95_M"]) if r["R95_M"] else np.nan for r in rows])
    p_unc, _ = d.flag(Pc, nm["sigma_a"])
    val = {"pos_dev_m": float(np.linalg.norm(cpp - out, axis=1).max()),
           "pc_dev_m": float(np.abs(c_spc - np.sqrt(Pc)).max()),
           "state_mismatch": int((c_unc != p_unc).sum()),
           "inversions": kud.label_inversions(fl)}
    val["ok"] = (val["pos_dev_m"] < 1.0 and val["pc_dev_m"] <= 1e-3 and val["state_mismatch"] == 0
                 and val["inversions"] == 0)
    g = ctx["S"]["gt_ok"]
    err = np.linalg.norm(cpp - ctx["G"], axis=1)[g]
    return {"fl": fl, "est": est, "err": err, "unc": c_unc[g], "r95": c_r95[g], "val": val, "resets": st["resets"]}


def flag_stats(err, unc, r95):
    bad, trk = err > 100, ~unc
    return {"n": len(err), "n_bad": int(bad.sum()),
            "cov": float(np.mean(err[trk] <= r95[trk])) if trk.any() else float("nan"),
            "recall": float(np.mean(unc[bad])) if bad.any() else float("nan"),
            "unc": float(np.mean(unc)), "prec": float(np.mean(bad[unc])) if unc.any() else float("nan")}


def acc(err):
    return (f"{err.mean():7.1f} {np.median(err):7.1f} {np.percentile(err, 90):7.1f}   "
            f"{100 * np.mean(err <= 20):5.1f} {100 * np.mean(err <= 50):5.1f} {100 * np.mean(err <= 100):5.1f}")


def main():
    assert not set(EXIT_PAIR) & HELD_OUT
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    R = [one(fl, calib, nm) for fl in EXIT_PAIR]
    print("validity: (a) |C++ - Python| track max  (b) sqrtPc max, Track_State mismatches  (c) label inversions")
    for r in R:
        v = r["val"]
        print(f"  {r['fl']}: {r['est']}  (a) {v['pos_dev_m']:.4f} m  (b) {v['pc_dev_m']:.5f} m, {v['state_mismatch']}  "
              f"(c) {v['inversions']}  -> {'ok' if v['ok'] else 'INVALID'}")
    print("\nlive accuracy: mean / median / p90 m, A@20 / A@50 / A@100 %;  flag: coverage / recall / UNCERTAIN / prec %")
    for r in R:
        s = flag_stats(r["err"], r["unc"], r["r95"])
        print(f"  {r['fl']:4s} n {s['n']:5d}  {acc(r['err'])}   flag {100 * s['cov']:5.1f} {100 * s['recall']:5.1f} "
              f"{100 * s['unc']:5.1f} {100 * s['prec']:5.1f}  ({s['n_bad']} > 100 m, {r['resets']} resets)")
    err = np.concatenate([r["err"] for r in R])
    unc = np.concatenate([r["unc"] for r in R])
    r95 = np.concatenate([r["r95"] for r in R])
    s = flag_stats(err, unc, r95)
    print(f"  ALL  n {s['n']:5d}  {acc(err)}   flag {100 * s['cov']:5.1f} {100 * s['recall']:5.1f} "
          f"{100 * s['unc']:5.1f} {100 * s['prec']:5.1f}  ({s['n_bad']} > 100 m)")
    if not all(r["val"]["ok"] for r in R):
        print("\nVALIDITY CHECK FAILED -> the look is VOID, not scored (see the pre-registration).")
        return
    med, a100 = float(np.median(err)), float(np.mean(err <= 100))
    a1, a2 = med <= 30.0, a100 >= 0.90
    f1, f3 = s["cov"] >= 0.90, s["unc"] <= 0.50
    testable = s["n_bad"] >= 20
    f2 = testable and s["recall"] >= 0.85
    if not (a1 and a2 and f1 and f3) or (testable and not f2):
        verdict = "FAIL"
    elif testable:
        verdict = "PASS -- Phase 4 exit criterion met"
    else:
        verdict = "INCONCLUSIVE (fewer than 20 stills > 100 m: flag recall untestable; Phase 4 NOT complete on this pair)"
    print(f"\n(A1) median {med:.1f} m <= 30: {a1}   (A2) A@100 {100 * a100:.1f}% >= 90: {a2}")
    print(f"(F1) coverage {100 * s['cov']:.1f}% >= 90: {f1}   (F2) recall {100 * s['recall']:.1f}% >= 85: "
          f"{f2 if testable else 'untestable'} [{s['n_bad']} stills > 100 m]   (F3) UNCERTAIN {100 * s['unc']:.1f}% <= 50: {f3}")
    print(f"VERDICT: {verdict}")


if __name__ == "__main__":
    main()
