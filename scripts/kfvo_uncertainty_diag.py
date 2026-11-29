#!/usr/bin/env python3
"""KF-VO failure-signal diagnostic (2026-11-29, DESIGN SET ONLY; INVESTIGATION_LOG "KF-VO Uncertainty: Failure Signal").

KF-VO's covariance describes the core error but is 4-16x overconfident in the tail: when the filter is locked onto a
wrong position it is confidently wrong. Which CAUSAL quantities the filter already has flag those stills? Per still i
(state after processing still i, live configuration = Python VO == C++ VO, causal pre-first-ok rule):

  sqrtP       sqrt of the per-axis covariance (the baseline: what the filter "believes")
  streak      rejected anchors since the last accepted one (not cleared by the recovery check)
  since_acc_m odometry path metres since the last accepted anchor
  rej_rate    fraction of anchors rejected among the past anchors in the consensus window (+-10 stills / 870 m, past only)
  cons_dis    |causal consensus at i - filter| (the recovery rule's own disagreement; 0 when no consensus exists)
  innov       |z - prediction| of the latest anchor (carried forward)

Targets: err > 100 m and err > 50 m. Scores: pooled and per-flight AUROC, and recall/precision when the top 10% of
stills (by the signal) are flagged. Reports only; nothing is adopted here.

  python3 scripts/kfvo_uncertainty_diag.py [--flights ...]

HELD-OUT TEST (--held-out-test; PRE-REGISTERED 2026-11-29, committed before it was ever run; the 8th held-out look).
Rule under test (no fitted parameter): TRACKING iff sqrtP <= sigma_a (frozen noise model), reporting
r95 = sqrt(5.991 (P + sigma_a^2)); else UNCERTAIN. Inputs fixed as the reset-variant look: anchors 02/05/11
split_vlad_xfeat, 06 split_vlad_xfeat_fp; live configuration (Python VO == C++ VO, causal pre-first-ok rule); window
+-10 stills; frozen KF-VO. Pooled over all held-out stills. PASS iff ALL of:
  (1) TRACKING r95 coverage (error <= r95) >= 90%
  (2) recall of stills with error > 100 m by UNCERTAIN >= 85%
  (3) share of stills flagged UNCERTAIN <= 50%
Pass -> add the state + radius to the C++ telemetry and live view (user decision); fail -> not adopted, no further look.
Predicted: coverage ~95%, recall ~90%, UNCERTAIN ~25%; 06's wrong-consensus tail is the likeliest TRACKING-but-wrong.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import causal_fusion_compare as cfc  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import FLIGHTS, HELD_OUT  # noqa: E402

HELD_OUT_TEST = {"02": ("split_vlad_xfeat", {"half": 10}), "05": ("split_vlad_xfeat", {"half": 10}),
                 "06": ("split_vlad_xfeat_fp", {"half": 10}), "11": ("split_vlad_xfeat", {"half": 10})}

SIGNALS = ("sqrtP", "streak", "since_acc_m", "rej_rate", "cons_dis", "innov")


def prep_live(fl, calib, est=None, win=None):
    orig = sof.predict_steps
    sof.predict_steps = lambda S, c, prior="speed": orig(S, c, prior=prior, causal_fallback=True)
    try:
        return cfc.prep(fl, calib, est, win)
    finally:
        sof.predict_steps = orig


def run(ctx, nm):
    """cfc.run_kf_vo, instrumented (identical output, asserted by the caller)."""
    sa2 = nm["sigma_a"] ** 2
    var = cfc.step_var(ctx, nm)
    n = ctx["n"]
    x, P = ctx["G"][0].copy(), sa2 * np.eye(2)
    out, consec = np.empty((n, 2)), 0
    sig = {k: np.zeros(n) for k in SIGNALS}
    streak, last_acc, innov = 0, 0, 0.0
    hist = []   # (still, rejected) per anchor seen
    for i in range(n):
        if i > 0:
            x = x + ctx["odo"][i - 1]; P = P + var[i - 1] * np.eye(2)
        z = ctx["gated"].get(i)
        if z is not None:
            r = z - x
            innov = float(np.linalg.norm(r))
            Sm = P + sa2 * np.eye(2)
            if r @ np.linalg.solve(Sm, r) > cfc.CHI2_2_99:
                consec += 1; streak += 1; hist.append((i, True))
                if consec >= cfc.RECOVER_AFTER:
                    c, clear = cfc._recover(ctx, i, x)
                    if c is not None:
                        x, P = c.copy(), sa2 * np.eye(2)
                    if clear:
                        consec = 0
            else:
                K = P @ np.linalg.inv(Sm)
                x = x + K @ r; P = (np.eye(2) - K) @ P; consec = 0
                streak, last_acc = 0, i; hist.append((i, False))
        out[i] = x
        sig["sqrtP"][i] = np.sqrt(P[0, 0])
        sig["streak"][i] = streak
        sig["since_acc_m"][i] = ctx["path_s"][i] - ctx["path_s"][last_acc]
        if ctx["half_m"] is not None:
            win = [rej for j, rej in hist if ctx["path_s"][i] - ctx["path_s"][j] <= ctx["half_m"]]
        else:
            win = [rej for j, rej in hist if i - j <= ctx["half"]]
        sig["rej_rate"][i] = np.mean(win) if win else 0.0
        c = cfc.cons_at(ctx, i, i)
        sig["cons_dis"][i] = 0.0 if np.isnan(c[0]) else float(np.linalg.norm(c - x))
        sig["innov"][i] = innov
    return out, sig


def auroc(score, y):
    """P(score of a positive > score of a negative), ties count half. NaN if one class is empty."""
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    # average ranks for ties
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def top_flag(score, y, q=0.10):
    k = max(1, int(round(q * len(score))))
    idx = np.argsort(-score, kind="mergesort")[:k]
    flagged = np.zeros(len(score), bool); flagged[idx] = True
    tp = int((flagged & y).sum())
    return tp / max(1, int(y.sum())), tp / k


def rule_row(err, sp, sa):
    unc = sp > sa
    r95 = np.sqrt(5.991 * (sp ** 2 + sa ** 2))
    tr, bad = ~unc, err > 100
    cov = 100 * np.mean(err[tr] <= r95[tr]) if tr.any() else float("nan")
    t100 = 100 * np.mean(bad[tr]) if tr.any() else float("nan")
    rec = 100 * (bad & unc).sum() / max(1, bad.sum())
    prec = 100 * np.mean(bad[unc]) if unc.any() else float("nan")
    return (f"{len(err):6d}  {100 * unc.mean():9.1f}  {cov:10.1f}  {t100:11.1f}  {rec:11.1f}  {prec:9.1f}  "
            f"{100 * bad.mean():9.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", default=",".join(FLIGHTS))
    ap.add_argument("--save", default=None, help="write per-still signals + error (npz) here")
    ap.add_argument("--held-out-test", action="store_true", help="the pre-registered held-out test (once)")
    a = ap.parse_args()
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    if a.held_out_test:
        assert set(HELD_OUT_TEST) == set(HELD_OUT) | {"06"}   # the held-out set when this one-shot test ran
        sa = nm["sigma_a"]
        allv = {"err": [], "sp": []}
        print("flight     n  UNCERTAIN%  TRACK cov%  TRACK>100m%  recall>100%  prec>100%   bad>100%")
        for fl, (est, win) in HELD_OUT_TEST.items():
            ctx = prep_live(fl, calib, est, win)
            out, sig = run(ctx, nm)
            ref, _ = cfc.run_kf_vo(ctx, nm)
            assert np.allclose(out, ref, atol=1e-9)
            err = np.linalg.norm(out - ctx["G"], axis=1)
            allv["err"].append(err); allv["sp"].append(sig["sqrtP"])
            print("  " + fl.ljust(4) + rule_row(err, sig["sqrtP"], sa))
        err, sp = np.concatenate(allv["err"]), np.concatenate(allv["sp"])
        print("  ALL " + rule_row(err, sp, sa))
        unc = sp > sa
        r95 = np.sqrt(5.991 * (sp ** 2 + sa ** 2))
        cov = float(np.mean(err[~unc] <= r95[~unc]))
        bad = err > 100
        rec = float((bad & unc).sum() / max(1, bad.sum()))
        share = float(unc.mean())
        c1, c2, c3 = cov >= 0.90, rec >= 0.85, share <= 0.50
        print(f"\n(1) coverage {100 * cov:.1f}% >= 90: {c1}  (2) recall {100 * rec:.1f}% >= 85: {c2}  "
              f"(3) UNCERTAIN {100 * share:.1f}% <= 50: {c3}   VERDICT: {'PASS' if c1 and c2 and c3 else 'FAIL'}")
        return
    pooled = {k: [] for k in SIGNALS + ("err", "fl")}
    per = {}
    for fl in a.flights.split(","):
        ctx = prep_live(fl, calib)
        out, sig = run(ctx, nm)
        ref, _ = cfc.run_kf_vo(ctx, nm)
        assert np.allclose(out, ref, atol=1e-9), f"{fl}: instrumented loop differs from run_kf_vo"
        err = np.linalg.norm(out - ctx["G"], axis=1)
        per[fl] = (sig, err)
        for k in SIGNALS:
            pooled[k].append(sig[k])
        pooled["err"].append(err); pooled["fl"].append(np.full(len(err), fl))
        print(f"  {fl}: n={ctx['n']}  bad>100m {100 * np.mean(err > 100):.1f}%  bad>50m {100 * np.mean(err > 50):.1f}%",
              flush=True)
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    for thr in (100.0, 50.0):
        y = P["err"] > thr
        print(f"\n=== target err > {thr:.0f} m: pooled {y.sum()} / {len(y)} stills ({100 * y.mean():.1f}%)")
        print(f"  {'signal':12s} {'AUROC':>6s}  {'top10% recall':>13s} {'precision':>9s}   per-flight AUROC "
              + " ".join(f"{f:>5s}" for f in per))
        for k in SIGNALS:
            rec, prec = top_flag(P[k], y)
            pf = " ".join(f"{auroc(per[f][0][k], per[f][1] > thr):5.2f}" for f in per)
            print(f"  {k:12s} {auroc(P[k], y):6.3f}  {100 * rec:12.1f}% {100 * prec:8.1f}%   {' ' * 16}{pf}")
    if a.save:
        np.savez(a.save, **P)


if __name__ == "__main__":
    main()
