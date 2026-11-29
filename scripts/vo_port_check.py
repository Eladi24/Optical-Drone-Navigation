#!/usr/bin/env python3
"""Acceptance check for the C++ stills-VO port (2026-11-29; plan "Port the stills VO to C++"; INVESTIGATION_LOG
"Stills VO C++ Port"). PRE-REGISTERED: this rule was committed before the first ./build/StillsVO run.

Design flights only: 01 03 04 08 10 av1 av2 (never held-out, never av3/av4). Frozen KF-VO (causal_fusion_compare.run_kf_vo,
frozen noise_model.json), anchors = the design CSVs (fusion_tail_diag.FLIGHTS), calibration = frozen dev W. Every KF-VO
run here uses predict_steps(..., causal_fallback=True) -- the zero step before the first ok pair that the C++ live VO
must use -- so the comparison isolates the VO itself. The cost of that causal rule (Python VO, whole-flight-median
fallback vs zero step) is reported separately, not judged.

  Stage A  candidate = CSV Files/stills_vo_cpp_uavvisloc_<f>.csv      (C++, original JPEG)   vs the Python VO CSV
  Stage B  candidate = CSV Files/stills_vo_cppvideo_uavvisloc_<f>.csv (C++, the live video)  vs the Stage A CSV

PASS (each stage) iff ALL of:
  (1) per flight: ok-flag agreement >= 97% of pairs
  (2) per flight: median |delta disp| <= 2 full-res px over pairs ok in both
  (3) KF-VO combined (mean of per-flight values) mean AND median each within +-2 m of the reference VO's
Stage A fail -> diagnose, no Stage B. Stage B fail -> the live loop reads the original JPEG by path instead.

Stage C (end-to-end live loop; criteria fixed 2026-11-29 after Stage B, before any live run; the live loop reads the
original JPEG -- Stage B's pre-registered consequence -- so the check-cpp standard applies). PASS iff ALL of:
  (i)   the run's pair log CSV Files/stills_vo_live_uavvisloc_<f>.csv meets the Stage A criteria vs the Python VO
  (ii)  valid raw matches identical to the committed replay run (<est>_kfvo)
  (iii) C++ filtered (<est>_kfvo_lvo) within 1 m of the Python KF-VO on the same anchors (Python VO, causal rule)
Predicted: exact (<= 1 mm), metrics equal to the replay run on av2 and 01 (no failed pair before the first ok one).

  python3 scripts/vo_port_check.py --stage A
  python3 scripts/vo_port_check.py --stage C --flights av2
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import FLIGHTS  # noqa: E402

CSV = {"py": "stills_vo_uavvisloc_{f}.csv", "cpp": "stills_vo_cpp_uavvisloc_{f}.csv",
       "cppvideo": "stills_vo_cppvideo_uavvisloc_{f}.csv", "live": "stills_vo_live_uavvisloc_{f}.csv"}
STAGES = {"A": ("py", "cpp"), "B": ("cpp", "cppvideo"), "C": ("py", "live")}


def stage_c(fl, calib, nm):
    est, win = FLIGHTS[fl]
    R, C = read_pairs(CSV["py"], fl), read_pairs(CSV["live"], fl)
    assert R.keys() == C.keys(), f"{fl}: pair sets differ"
    agree = np.mean([R[k][0] == C[k][0] for k in R])
    both = [k for k in R if R[k][0] and C[k][0]]
    med = float(np.median([np.hypot(R[k][1][0] - C[k][1][0], R[k][1][1] - C[k][1][1]) for k in both]))
    ok_i = agree >= 0.97 and med <= 2.0
    orig = sof.predict_steps
    sof.predict_steps = lambda S, c, prior="speed": orig(S, c, prior=prior, causal_fallback=True)
    try:
        ctx = cfc.prep(fl, calib, est + "_kfvo_lvo", win)
        py, _ = cfc.run_kf_vo(ctx, nm)
    finally:
        sof.predict_steps = orig
    rows0 = next(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
    lat0, lng0 = float(rows0["lat"]), float(rows0["lon"]); ml = sof.m_lng(lat0)

    def tel(e):
        return {int(r["Frame"]): r for r in csv.DictReader(open(
            sof.CSV_DIR / f"video_telemetry_{e}_uavvisloc_uavvisloc_{fl}.csv", newline=""))}

    def col(t, la, lo):
        return np.array([[(float(t[int(v) - 1][lo]) - lng0) * ml, (float(t[int(v) - 1][la]) - lat0) * sof.M_LAT]
                         for v in ctx["S"]["vid_num"]])
    live, rep = tel(est + "_kfvo_lvo"), tel(est + "_kfvo")
    valid = np.array([rep[int(v) - 1]["Measurement_Valid"] == "1" for v in ctx["S"]["vid_num"]])
    raw_same = np.allclose(col(live, "Raw_Lat", "Raw_Lng")[valid], col(rep, "Raw_Lat", "Raw_Lng")[valid], atol=1e-9, rtol=0)
    cpp = col(live, "Filtered_Lat", "Filtered_Lng")
    dev = float(np.linalg.norm(cpp - py, axis=1).max())
    ok = ok_i and raw_same and dev <= 1.0
    print(f"=== {fl}: (i) pair log agree {100 * agree:.2f}% med|dd| {med:.3f} px -> {'PASS' if ok_i else 'FAIL'}; "
          f"(ii) raw identical to replay run: {raw_same}; (iii) max dev C++ live vs Python {dev:.4f} m -> "
          f"{'PASS' if dev <= 1.0 else 'FAIL'}   STAGE C {'PASS' if ok else 'FAIL'}")
    print("               mean median     p90   A@20  A@50 A@100")
    print(f"  {'live VO':10s} {cfc.fmt(cfc.score(ctx, cpp))}")
    print(f"  {'replay':10s} {cfc.fmt(cfc.score(ctx, col(rep, 'Filtered_Lat', 'Filtered_Lng')))}")


def read_pairs(name, fl):
    out = {}
    for r in csv.DictReader(open(sof.CSV_DIR / name.format(f=fl), newline="")):
        if r["From_Num"].startswith("#"):
            continue
        ok = bool(r["Disp_X_Px"]) and int(r["Inliers"]) >= sof.MIN_VO_INLIERS
        d = (float(r["Disp_X_Px"]), float(r["Disp_Y_Px"])) if r["Disp_X_Px"] else None
        out[(int(r["From_Num"]), int(r["To_Num"]))] = (ok, d)
    return out


def kfvo(fl, vo_csv, calib, nm, causal=True):
    sof.VO_CSV = vo_csv
    orig = sof.predict_steps
    sof.predict_steps = lambda S, c, prior="speed": orig(S, c, prior=prior, causal_fallback=causal)
    try:
        ctx = cfc.prep(fl, calib)
        out, st = cfc.run_kf_vo(ctx, nm)
        return cfc.score(ctx, out), st
    finally:
        sof.predict_steps = orig
        sof.VO_CSV = CSV["py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--flights", default=",".join(FLIGHTS))
    a = ap.parse_args()
    fls = a.flights.split(",")
    assert set(fls) <= set(FLIGHTS), "design flights only"
    ref, cand = STAGES[a.stage]
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    if a.stage == "C":
        for fl in fls:
            stage_c(fl, calib, nm)
        return
    res, all_ok = {"ref": {}, "cand": {}}, True
    print(f"Stage {a.stage}: candidate {CSV[cand]} vs reference {CSV[ref]}")
    print("flight  pairs  ok_ref ok_cand  agree%  med|dd|px  p90|dd|  | KF-VO ref (mean med)  cand (mean med)  resets r/c")
    for fl in fls:
        R, C = read_pairs(CSV[ref], fl), read_pairs(CSV[cand], fl)
        assert R.keys() == C.keys(), f"{fl}: pair sets differ"
        agree = np.mean([R[k][0] == C[k][0] for k in R])
        both = [k for k in R if R[k][0] and C[k][0]]
        dd = np.array([np.hypot(R[k][1][0] - C[k][1][0], R[k][1][1] - C[k][1][1]) for k in both])
        med = float(np.median(dd)) if len(dd) else float("nan")
        res["ref"][fl], sr = kfvo(fl, CSV[ref], calib, nm)
        res["cand"][fl], sc = kfvo(fl, CSV[cand], calib, nm)
        ok1, ok2 = agree >= 0.97, med <= 2.0
        all_ok &= ok1 and ok2
        print(f"  {fl:4s} {len(R):6d} {sum(v[0] for v in R.values()):6d} {sum(v[0] for v in C.values()):7d}  "
              f"{100 * agree:6.2f}{'' if ok1 else '!'}  {med:8.3f}{'' if ok2 else '!'}  "
              f"{np.percentile(dd, 90) if len(dd) else float('nan'):7.2f}  | "
              f"{res['ref'][fl]['mean']:8.1f} {res['ref'][fl]['median']:6.1f}   "
              f"{res['cand'][fl]['mean']:8.1f} {res['cand'][fl]['median']:6.1f}   {sr['resets']}/{sc['resets']}", flush=True)
    comb = {k: {m: float(np.mean([res[k][f][m] for f in fls])) for m in ("mean", "median", "p90", "A@50")} for k in res}
    d_mean, d_med = comb["cand"]["mean"] - comb["ref"]["mean"], comb["cand"]["median"] - comb["ref"]["median"]
    ok3 = abs(d_mean) <= 2.0 and abs(d_med) <= 2.0
    print(f"\nKF-VO combined  ref {comb['ref']['mean']:.2f}/{comb['ref']['median']:.2f}  cand "
          f"{comb['cand']['mean']:.2f}/{comb['cand']['median']:.2f}  (delta {d_mean:+.2f} / {d_med:+.2f} m)")
    print(f"criteria: (1)+(2) per flight {'PASS' if all_ok else 'FAIL'}; (3) {'PASS' if ok3 else 'FAIL'}  ->  "
          f"STAGE {a.stage} {'PASS' if all_ok and ok3 else 'FAIL'}")
    if a.stage == "A":   # declared side measurement, not judged
        print("\ncost of the causal pre-first-ok rule (Python VO; whole-flight median -> zero step), mean/median m:")
        for fl in fls:
            nc, _ = kfvo(fl, CSV["py"], calib, nm, causal=False)
            print(f"  {fl:4s} {nc['mean']:7.1f} {nc['median']:6.1f}  ->  {res['ref'][fl]['mean']:7.1f} "
                  f"{res['ref'][fl]['median']:6.1f}")


if __name__ == "__main__":
    main()
