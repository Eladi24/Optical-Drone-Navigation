#!/usr/bin/env python3
"""End-to-end check of the C++ clear-evidence UNCERTAIN flag on one live run (2026-12-17; DESIGN SET ONLY).

After a live C++ KF-VO run of a design flight (v3 off), compares:
  1. positions: the new run's Filtered_Lat/Lng vs the committed run of the same flight (git HEAD): the flag is report-only,
     so they must agree (< 1 mm; matching is deterministic)
  2. the flag: the run's Sqrt_P_M / Sqrt_Pc_M / Track_State columns vs scripts/clear_evidence_flag_design.py run_with_pc
     replayed on THAT run's own anchors, runner-ups and live VO pair log (|sqrt diff| <= 1e-3 m; the CSV keeps 4 decimals)
and prints the flight's flag metrics (coverage / recall / UNCERTAIN share), for the record only.

  python3 scripts/clear_evidence_flag_cpp_check.py av6
"""
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import clear_evidence_flag_design as d  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402


def committed_filtered(fl, est, ctx):
    rel = f"CSV Files/video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv"
    txt = subprocess.run(["git", "show", f"HEAD:{rel}"], capture_output=True, text=True, check=True,
                         cwd=sof.REPO).stdout
    tel = {int(r["Frame"]): r for r in csv.DictReader(io.StringIO(txt))}
    return d.cpp_positions(ctx, tel)


def main():
    fl = sys.argv[1] if len(sys.argv) > 1 else "av6"
    est, win = d.RUNS[fl]
    assert not est.endswith("_dev"), "the flag is off with the compass deviation (v3)"
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    ctx = d.load_ctx(fl, calib, est, win)
    tel = d.telemetry(fl, est)
    if "Sqrt_Pc_M" not in next(iter(tel.values())):
        sys.exit(f"{fl}: the telemetry has no flag columns -- run the C++ pipeline first")
    new = d.cpp_positions(ctx, tel)
    old = committed_filtered(fl, est, ctx)
    dpos = np.linalg.norm(new - old, axis=1).max()
    print(f"1. positions vs committed run: max {dpos * 1000:.3f} mm -> {'PASS' if dpos < 1e-3 else 'FAIL'}")

    out, P, Pc = d.run_with_pc(ctx, nm, d.runner_up_ratio(ctx, tel))
    rows = [tel[int(v) - 1] for v in ctx["S"]["vid_num"]]
    cp = np.array([float(r["Sqrt_P_M"]) for r in rows])
    cpc = np.array([float(r["Sqrt_Pc_M"]) for r in rows])
    cst = np.array([r["Track_State"] == "UNCERTAIN" for r in rows])
    dp, dpc = np.abs(cp - np.sqrt(P)).max(), np.abs(cpc - np.sqrt(Pc)).max()
    unc, r95 = d.flag(Pc, nm["sigma_a"])
    same_state = int((cst != unc).sum())
    ok = dp <= 1e-3 and dpc <= 1e-3 and same_state == 0
    print(f"2. flag vs Python replay: sqrtP max {dp:.5f} m, sqrtPc max {dpc:.5f} m, Track_State mismatches {same_state}"
          f" -> {'PASS' if ok else 'FAIL'}")
    s = d.per_flight(ctx, out, Pc, nm["sigma_a"])
    print(f"   {fl} (record only): coverage {100 * s['cov']:.1f}%, recall {100 * s['recall_any']:.1f}% of "
          f"{s['n_bad']} stills > 100 m, UNCERTAIN {100 * s['unc']:.1f}%")
    sys.exit(0 if dpos < 1e-3 and ok else 1)


if __name__ == "__main__":
    main()
