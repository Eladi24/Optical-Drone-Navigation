#!/usr/bin/env python3
"""(c) "I'm lost" flag, step 1: what distinguishes harmful ACCEPTED anchors? (2026-12-15, DESIGN SET ONLY; report only)

Why again: anchor_signal_diag / anchor_evidence_diag called an anchor wrong when > 150 m off and found almost none
accepted. av6's tail (accepted anchors 60-135 m off) and flight 10's loss (213 and 240 m, next to an already drifted
estimate) show the harmful ones are partly NEAR MISSES that the 150 m label counts as correct. Here an accepted anchor is
  good      error <= 56.5 m  (the 95% radius of the frozen anchor noise, sqrt(5.991) * sigma_a)
  harmful   error >  56.5 m
Data: current-pipeline runs with the per-match evidence columns (01 06 10 av2 av5 av6). Live KF-VO, frozen, v3 off.
Part 1, per accepted anchor: AUROC of each causal feature for harmful vs good.
  inliers, ru_ratio (runner-up / winner), aniso, abs_rot, dscale (as anchor_evidence_diag); maha (innovation^2 in the gate's
  own units); sqrtP_pre (the filter's uncertainty just before the update); since_m (path since the last accepted anchor)
Part 2, per still: AUROC of state signals for filter error > 100 m, on all stills and on the BLIND SPOT only (stills the
closed sqrtP rule calls TRACKING).
  sqrtP, rej_rate and cons_dis (as kfvo_uncertainty_diag), drift_m = path since the last UNAMBIGUOUS accepted anchor
  (ru_ratio < 0.5, the cut declared 2026-11-29, not tuned here), amb_rate = share of ambiguous anchors in the past window
Exploratory: nothing is adopted and no threshold is chosen here.

  python3 scripts/accepted_anchor_diag.py [--list FLIGHT]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import kfvo_uncertainty_diag as kud  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402

UAV, AV = {"half": 10}, {"half_m": 870.0}
RUNS = {"01": ("split_vlad_xfeat_rc_kfvo_lvo", UAV), "06": ("split_vlad_xfeat_fp_rc_kfvo_lvo", UAV),
        "10": ("split_vlad_xfeat_fp_rc_kfvo_lvo_dev", UAV), "av2": ("split_vlad_xfeat_fp_rc_kfvo_lvo", AV),
        "av5": ("split_vlad_xfeat_fp_rc_kfvo_lvo", AV), "av6": ("split_vlad_xfeat_fp_rc_kfvo_lvo", AV)}
# 10's run had v3 on: its matches do not depend on the filter, and the filter is replayed here with v3 off.
A_FEAT = ("inliers", "ru_ratio", "aniso", "abs_rot", "dscale", "maha", "sqrtP_pre", "since_m")
S_FEAT = ("sqrtP", "rej_rate", "cons_dis", "drift_m", "amb_rate")
AMBIGUOUS = 0.5


def evidence(fl, est, ctx):
    tel = {int(r["Frame"]): r for r in csv.DictReader(open(
        sof.CSV_DIR / f"video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv", newline=""))}
    ev, scales = {}, []
    for i in sorted(ctx["gated"]):
        r = tel[int(ctx["S"]["vid_num"][i]) - 1]
        inl, sc = float(r["Inliers"]), float(r["H_Scale"])
        ref = np.median(scales[-25:]) if len(scales) >= 5 else sc
        ev[i] = {"inliers": -inl, "ru_ratio": float(r["RunnerUp_Inliers"]) / inl, "aniso": float(r["H_Aniso"]),
                 "abs_rot": abs(float(r["H_Rot_Deg"])), "dscale": abs(np.log(max(sc, 1e-6) / max(ref, 1e-6)))}
        scales.append(sc)
    return ev


def run(ctx, nm, ev):
    """cfc.run_kf_vo instrumented (identical output, asserted): accepted-anchor records and per-still signals."""
    sa2, var, n, ps = nm["sigma_a"] ** 2, cfc.step_var(ctx, nm), ctx["n"], ctx["path_s"]
    x, P, consec = ctx["G"][0].copy(), sa2 * np.eye(2), 0
    out, sig, recs, hist = np.empty((n, 2)), {k: np.zeros(n) for k in S_FEAT}, [], []
    last, last_clear = 0, 0
    for i in range(n):
        if i > 0:
            x = x + ctx["odo"][i - 1]; P = P + var[i - 1] * np.eye(2)
        z = ctx["gated"].get(i)
        if z is not None:
            r, Sm = z - x, P + sa2 * np.eye(2)
            m2, rej, amb = r @ np.linalg.solve(Sm, r), False, ev[i]["ru_ratio"] >= AMBIGUOUS
            if m2 > cfc.CHI2_2_99:
                consec, rej = consec + 1, True
                if consec >= cfc.RECOVER_AFTER:
                    c, clear = cfc._recover(ctx, i, x)
                    if c is not None:
                        x, P = c.copy(), sa2 * np.eye(2)
                    if clear:
                        consec = 0
            else:
                recs.append({**ev[i], "i": i, "maha": m2, "sqrtP_pre": np.sqrt(P[0, 0]), "since_m": ps[i] - ps[last],
                             "err": np.linalg.norm(z - ctx["G"][i]), "pre": np.linalg.norm(x - ctx["G"][i])})
                K = P @ np.linalg.inv(Sm)
                x = x + K @ r; P = (np.eye(2) - K) @ P; consec = 0
                recs[-1]["post"] = np.linalg.norm(x - ctx["G"][i])
                last = i
                if not amb:
                    last_clear = i
            hist.append((i, rej, amb))
        out[i] = x
        near = [(a, b) for j, a, b in hist if (ps[i] - ps[j] <= ctx["half_m"] if ctx["half_m"] is not None
                                               else i - j <= ctx["half"])]
        c = cfc.cons_at(ctx, i, i)
        for k, v in (("sqrtP", np.sqrt(P[0, 0])), ("rej_rate", np.mean([a for a, _ in near]) if near else 0.0),
                     ("amb_rate", np.mean([b for _, b in near]) if near else 0.0), ("drift_m", ps[i] - ps[last_clear]),
                     ("cons_dis", 0.0 if np.isnan(c[0]) else np.linalg.norm(c - x))):
            sig[k][i] = v
    return out, sig, recs


def table(title, feats, rows, y):
    """rows: {flight: {feature: array}}, y: {flight: bool array}."""
    print(f"\n{title}\n{'':11}" + "".join(f"{f:>7}" for f in rows) + f"{'pooled':>9}")
    print(f"{'positives':11}" + "".join(f"{int(y[f].sum()):4d}/{len(y[f]):<4d}"[:8].rjust(7) for f in rows)
          + f"   {sum(int(v.sum()) for v in y.values())}/{sum(len(v) for v in y.values())}")
    for k in feats:
        cells = [kud.auroc(np.asarray(rows[f][k], float), y[f]) if min(y[f].sum(), (~y[f]).sum()) >= 3 else np.nan
                 for f in rows]
        p = kud.auroc(np.concatenate([rows[f][k] for f in rows]).astype(float), np.concatenate([y[f] for f in rows]))
        print(f"{k:11}" + "".join("      -" if np.isnan(c) else f"{c:7.2f}" for c in cells) + f"{p:9.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", default=None, help="print every harmful accepted anchor of one flight")
    a = ap.parse_args()
    assert not set(RUNS) & HELD_OUT
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    good_r = np.sqrt(5.991) * nm["sigma_a"]
    A, yA, S, yS, B, yB = {}, {}, {}, {}, {}, {}
    print(f"good <= {good_r:.1f} m.  accepted anchors and what the harmful ones do to the filter error")
    for fl, (est, win) in RUNS.items():
        ctx = kud.prep_live(fl, calib, est, win)
        out, sig, recs = run(ctx, nm, evidence(fl, est, ctx))
        assert np.allclose(out, cfc.run_kf_vo(ctx, nm)[0], atol=1e-9)
        g = ctx["S"]["gt_ok"]
        recs = [r for r in recs if g[r["i"]]]
        err = np.linalg.norm(out - ctx["G"], axis=1)
        A[fl] = {k: np.array([r[k] for r in recs]) for k in A_FEAT}
        yA[fl] = np.array([r["err"] > good_r for r in recs])
        S[fl], yS[fl] = {k: v[g] for k, v in sig.items()}, err[g] > 100
        blind = g & (sig["sqrtP"] <= nm["sigma_a"])
        B[fl], yB[fl] = {k: v[blind] for k, v in sig.items()}, err[blind] > 100
        bad = [r for r in recs if r["err"] > good_r]
        if bad:
            e = np.array([r["err"] for r in bad])
            d = np.array([r["post"] - r["pre"] for r in bad])
            print(f"  {fl:>4}: {len(recs):4d} accepted, {len(bad):3d} harmful: {np.sum(e <= 100)} at 57-100 m, "
                  f"{np.sum((e > 100) & (e <= 150))} at 100-150, {np.sum(e > 150)} over 150; filter already > 57 m off "
                  f"before {100 * np.mean([r['pre'] > good_r for r in bad]):.0f}%; made error worse {100 * np.mean(d > 0):.0f}%")
        else:
            print(f"  {fl:>4}: {len(recs):4d} accepted, 0 harmful")
        if a.list == fl:
            for r in bad:
                print("      still {i} err {err:.0f} filter {pre:.0f}->{post:.0f}  inl {n:.0f} ru {ru_ratio:.2f} aniso "
                      "{aniso:.2f} rot {abs_rot:.0f} maha {maha:.1f} sqrtP {sqrtP_pre:.0f} since {since_m:.0f} m"
                      .format(n=-r["inliers"], **{k: v for k, v in r.items() if k != "inliers"}))
    table("PART 1  accepted anchors: AUROC harmful vs good (0.5 = no information)", A_FEAT, A, yA)
    table("PART 2a  all stills: AUROC for error > 100 m", S_FEAT, S, yS)
    table("PART 2b  blind spot (sqrtP says TRACKING): AUROC for error > 100 m", S_FEAT, B, yB)


if __name__ == "__main__":
    main()
