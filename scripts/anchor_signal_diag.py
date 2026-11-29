#!/usr/bin/env python3
"""Anchor-side failure signal, step 1 (2026-11-29, DESIGN SET ONLY; INVESTIGATION_LOG "Anchor-Side Signal").

The sqrtP rule (TRACKING iff sqrtP <= sigma_a) failed held-out because of confidently-wrong anchors (06). This asks what
the EXISTING per-match information says, before any C++ instrumentation. Per gated anchor (inliers >= 16) on the design
flights, live configuration (Python VO == C++ VO, causal rule), frozen KF-VO:
  correct      anchor within R_AGREE (150 m) of GPS ground truth (label, never an input)
  inliers      the matcher's re-centred inlier count (the only per-match strength in the telemetry CSV)
  accepted     passed KF-VO's chi-square gate
Reports: AUROC of inliers for correct-vs-wrong (all gated anchors, and accepted only); how many wrong anchors the gate
accepts, and how far off they are; and for the TRACKING-but->100 m stills (the sqrtP rule's blind spot) whether the
filter had just ACCEPTED wrong anchors or was running on after a wrong reset.

  python3 scripts/anchor_signal_diag.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import FLIGHTS  # noqa: E402
from kfvo_uncertainty_diag import auroc, prep_live  # noqa: E402

R = sof.R_AGREE


def run(ctx, nm):
    """cfc.run_kf_vo with per-anchor records (identical output, asserted by the caller)."""
    sa2 = nm["sigma_a"] ** 2
    var = cfc.step_var(ctx, nm)
    x, P = ctx["G"][0].copy(), sa2 * np.eye(2)
    out, consec, recs, sqrtP, last_event = np.empty((ctx["n"], 2)), 0, [], np.empty(ctx["n"]), []
    ev = ("start", 0)
    inl = dict(zip(ctx["ga_idx"].tolist(), ctx["ga_inl"].tolist()))
    for i in range(ctx["n"]):
        if i > 0:
            x = x + ctx["odo"][i - 1]; P = P + var[i - 1] * np.eye(2)
        z = ctx["gated"].get(i)
        if z is not None:
            r = z - x
            Sm = P + sa2 * np.eye(2)
            rej = r @ np.linalg.solve(Sm, r) > cfc.CHI2_2_99
            recs.append({"i": i, "inl": inl[i], "err": float(np.linalg.norm(z - ctx["G"][i])), "acc": not rej})
            if rej:
                consec += 1
                if consec >= cfc.RECOVER_AFTER:
                    c, clear = cfc._recover(ctx, i, x)
                    if c is not None:
                        x, P = c.copy(), sa2 * np.eye(2); ev = ("reset", i)
                    if clear:
                        consec = 0
            else:
                K = P @ np.linalg.inv(Sm)
                x = x + K @ r; P = (np.eye(2) - K) @ P; consec = 0
                ev = ("accept_wrong" if recs[-1]["err"] > R else "accept_ok", i)
        out[i] = x
        sqrtP[i] = np.sqrt(P[0, 0])
        last_event.append(ev)
    return out, recs, sqrtP, last_event


def main():
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    sa = nm["sigma_a"]
    allr, blind = [], {"accept_wrong": 0, "accept_ok": 0, "reset": 0, "start": 0}
    print("flight  anchors  wrong%  AUROC(inl)  accepted  acc_wrong  acc_wrong_err_med  AUROC(inl|acc)  blind-spot stills")
    for fl in FLIGHTS:
        ctx = prep_live(fl, calib)
        out, recs, sqrtP, last_event = run(ctx, nm)
        ref, _ = cfc.run_kf_vo(ctx, nm)
        assert np.allclose(out, ref, atol=1e-9), fl
        err = np.linalg.norm(out - ctx["G"], axis=1)
        inl = np.array([r["inl"] for r in recs]); wrong = np.array([r["err"] > R for r in recs])
        acc = np.array([r["acc"] for r in recs]); aerr = np.array([r["err"] for r in recs])
        blind_idx = np.where((sqrtP <= sa) & (err > 100))[0]
        kinds = {}
        for i in blind_idx:
            k = last_event[i][0]
            kinds[k] = kinds.get(k, 0) + 1; blind[k] += 1
        a_acc = auroc(-inl[acc], wrong[acc]) if acc.any() else float("nan")
        print(f"  {fl:4s} {len(recs):8d} {100 * wrong.mean():6.1f}  {auroc(-inl, wrong):10.3f}  {acc.sum():8d}  "
              f"{(acc & wrong).sum():9d}  {np.median(aerr[acc & wrong]) if (acc & wrong).any() else float('nan'):17.0f}  "
              f"{a_acc:14.3f}  {len(blind_idx):4d} {kinds}")
        for r in recs:
            r["fl"] = fl
        allr += recs
    inl = np.array([r["inl"] for r in allr]); wrong = np.array([r["err"] > R for r in allr])
    acc = np.array([r["acc"] for r in allr])
    print(f"\npooled: {len(allr)} gated anchors, {100 * wrong.mean():.1f}% wrong; AUROC(low inliers -> wrong) "
          f"{auroc(-inl, wrong):.3f}; gate accepts {acc.sum()} ({(acc & wrong).sum()} wrong = "
          f"{100 * (acc & wrong).sum() / max(1, acc.sum()):.1f}% of accepted); AUROC among accepted "
          f"{auroc(-inl[acc], wrong[acc]):.3f}")
    print(f"inliers: correct median {np.median(inl[~wrong]):.0f} (p25 {np.percentile(inl[~wrong], 25):.0f}), "
          f"wrong median {np.median(inl[wrong]):.0f} (p75 {np.percentile(inl[wrong], 75):.0f})")
    print(f"blind-spot stills (TRACKING but > 100 m), by the filter's last event: {blind}")


if __name__ == "__main__":
    main()
