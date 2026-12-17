"""Generates the C++ <-> Python parity fixture for the clear-evidence UNCERTAIN flag (tests/test_vo_kalman.cpp).

Uses the project's REAL Python reference: scripts/clear_evidence_flag_design.py run_with_pc (the pre-registered design
run's filter + Pc, 2026-12-17) on design flight 10's own anchors, runner-up counts and C++ live VO pair log. Flight 10
is small (144 stills) yet exercises every branch: clear and ambiguous accepted anchors (25% ambiguous), 25 rejected
anchors and 2 resets. The C++ VoKalmanFilter must reproduce position, P and Pc at every still.

    source ../CV_IP/cv_env/bin/activate
    python3 -I tests/fixtures/make_kfvo_flag_fixture.py

Output (committed, ~25 KB): tests/fixtures/kfvo_flag_flight10.csv
    line 1: "# sigma_a=..., chi2=..., r_agree=..., min_inliers=..., min_support=..., recover_after=..., half_stills=..."
    then still,dE,dN,var,has_anchor,z_e,z_n,inliers,runner_up,exp_e,exp_n,exp_P,exp_Pc   (dE/dN/var: the step ENDING at
    this still, 0 on still 0; has_anchor=1 only for gated anchors, inliers >= 16)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "scripts"))
import causal_fusion_compare as cfc  # noqa: E402
import clear_evidence_flag_design as d  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402

FL = "10"


def main():
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    est, win = d.RUNS[FL]
    ctx = d.load_ctx(FL, calib, est, win)
    assert ctx["half_m"] is None, "the fixture assumes a still-count consensus window"
    tel = d.telemetry(FL, est)
    ru = d.runner_up_ratio(ctx, tel)
    out, P, Pc = d.run_with_pc(ctx, nm, ru)
    var = cfc.step_var(ctx, nm)
    stats = cfc.run_kf_vo(ctx, nm)[1]
    assert stats["resets"] >= 1 and stats["rejected"] >= 1
    rows = []
    for i in range(ctx["n"]):
        dE, dN, v = (ctx["odo"][i - 1][0], ctx["odo"][i - 1][1], var[i - 1]) if i else (0.0, 0.0, 0.0)
        z = ctx["gated"].get(i)
        if z is not None:
            r = tel[int(ctx["S"]["vid_num"][i]) - 1]
            a = (1, z[0], z[1], int(r["Inliers"]), int(r["RunnerUp_Inliers"]))
        else:
            a = (0, 0.0, 0.0, 0, 0)
        rows.append([i, dE, dN, v, *a, out[i, 0], out[i, 1], P[i], Pc[i]])
    path = HERE / f"kfvo_flag_flight{FL}.csv"
    with open(path, "w") as f:
        f.write(f"# sigma_a={nm['sigma_a']!r}, chi2={cfc.CHI2_2_99!r}, r_agree={sof.R_AGREE!r}, "
                f"min_inliers={cfc.MIN_INL}, min_support={sof.MIN_SUPPORT}, recover_after={cfc.RECOVER_AFTER}, "
                f"half_stills={ctx['half']}\n")
        f.write("still,dE,dN,var,has_anchor,z_e,z_n,inliers,runner_up,exp_e,exp_n,exp_P,exp_Pc\n")
        for row in rows:
            f.write(",".join(repr(float(x)) if isinstance(x, (float, np.floating)) else str(x) for x in row) + "\n")
    amb = sum(1 for i, z in ctx["gated"].items() if ru[i] >= d.CUT)
    print(f"wrote {path} ({len(rows)} stills, {len(ctx['gated'])} anchors, {amb} ambiguous, "
          f"{stats['rejected']} rejected, {stats['resets']} resets)")


if __name__ == "__main__":
    main()
