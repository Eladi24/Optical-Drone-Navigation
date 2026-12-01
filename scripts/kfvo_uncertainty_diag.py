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
RESULT: FAIL (coverage 89.8%, recall 82.7%), driven by 06's mislabelled frames 92-183 (found afterwards).

FRESH TEST (--fresh-test; PRE-REGISTERED 2026-12-01, committed before av5/av6 were run or looked at). The SAME rule and
the SAME pass conditions (1)-(3) as the held-out test, unchanged, pooled over the fresh AerialVL sequences av5
(long_trajtr/2023-03-18-12-18-25, midday) and av6 (short_trajtr/2023-03-18-16-30-27, late afternoon). Inputs: the anchors of
the default C++ run (`./build/Main split_vlad_xfeat d uavvisloc_av5|6`, estimator split_vlad_xfeat[_fp]_rc_kfvo_lvo), the
Python stills VO (== C++ VO), the frozen noise model, window --half-m 870. Validity checks (reported; a failure voids the
look instead of scoring it): (a) the Python replay reproduces the C++ live track (Filtered_Lat/Lng) to < 1 m at every still;
(b) the GPS labels have no timestamp inversion. Condition (2) needs failures to detect: with fewer than 20 pooled stills
over 100 m it is untestable and the verdict is INCONCLUSIVE (not adopted on this evidence; more fresh data needed). Pass -> TRACKING/UNCERTAIN + r95 go into the C++ telemetry and live view;
fail -> not adopted; the rule is closed (no further look). Also reported, not tested: live mean/median/p90 and A@20/50/100
per sequence and pooled (the current system against the Phase 4 exit criterion; NOT the exit test itself, which needs
data unseen by the tails/precision work that follows).
Predictions (written before the data was downloaded): coverage ~93%, recall ~85% if testable, UNCERTAIN ~30% (between
the design set and held-out 02/05/11); av5 (midday, 4.4 km, long route) live median 30-45 m and A@100 >= 80%; av6 (late
afternoon, 3.6 km) median 25-40 m and A@100 >= 85%; the likeliest failure mode is a reset onto a wrong consensus (av3).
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

FRESH_TEST = ("av5", "av6")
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


def fresh_estimator(fl):
    """The default C++ run's telemetry: footprint crops apply below 225 m, so exactly one of these must exist."""
    found = [e for e in ("split_vlad_xfeat_fp_rc_kfvo_lvo", "split_vlad_xfeat_rc_kfvo_lvo")
             if (sof.CSV_DIR / f"video_telemetry_{e}_uavvisloc_uavvisloc_{fl}.csv").exists()]
    if len(found) != 1:
        raise SystemExit(f"{fl}: expected exactly one default live run, found {found}")
    return found[0]


def cpp_track(fl, est, ctx):
    """C++ live Filtered_Lat/Lng per still, in the same local metric frame as ctx['G']."""
    import csv
    rows = list(csv.DictReader(open(sof.CSV_DIR / f"video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv", newline="")))
    S = ctx["S"]
    lab = list(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
    lat0, lng0 = float(lab[0]["lat"]), float(lab[0]["lon"])
    ml = sof.m_lng(lat0)
    by_frame = {int(r["Frame"]): r for r in rows}
    out = np.full((ctx["n"], 2), np.nan)
    for i, v in enumerate(S["vid_num"]):
        r = by_frame.get(int(v) - 1)
        if r is not None:
            out[i] = ((float(r["Filtered_Lng"]) - lng0) * ml, (float(r["Filtered_Lat"]) - lat0) * sof.M_LAT)
    return out


def label_inversions(fl):
    import csv
    from datetime import datetime
    t = [datetime.fromisoformat(r["date"]) for r in csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline=""))]
    return sum(b < a for a, b in zip(t, t[1:]))


def fresh_test(calib, nm):
    sa = nm["sigma_a"]
    allv = {"err": [], "sp": []}
    valid = True
    print("flight     n  UNCERTAIN%  TRACK cov%  TRACK>100m%  recall>100%  prec>100%   bad>100%")
    rows = []
    for fl in FRESH_TEST:
        est = fresh_estimator(fl)
        ctx = prep_live(fl, calib, est, {"half_m": 870.0})
        out, sig = run(ctx, nm)
        ref, _ = cfc.run_kf_vo(ctx, nm)
        assert np.allclose(out, ref, atol=1e-9)
        cpp = cpp_track(fl, est, ctx)
        dev = np.linalg.norm(cpp - out, axis=1)
        inv = label_inversions(fl)
        ok_a = bool(np.all(np.isfinite(dev)) and dev.max() < 1.0)
        valid &= ok_a and inv == 0
        err = np.linalg.norm(out - ctx["G"], axis=1)
        allv["err"].append(err); allv["sp"].append(sig["sqrtP"])
        print("  " + fl.ljust(4) + rule_row(err, sig["sqrtP"], sa))
        rows.append((fl, est, err, np.nanmax(dev), inv))
    err, sp = np.concatenate(allv["err"]), np.concatenate(allv["sp"])
    print("  ALL " + rule_row(err, sp, sa))
    print("\nvalidity: (a) Python replay vs C++ live max deviation; (b) label timestamp inversions")
    for fl, est, _, d, inv in rows:
        print(f"  {fl}: {est}  max |py - cpp| {d:.3f} m  inversions {inv}")
    print("\nlive accuracy (reported, not tested): mean / median / p90 m, A@20/50/100 %")
    for fl, _, e, _, _ in rows + [("ALL", None, err, None, None)]:
        print(f"  {fl:4s} {e.mean():7.1f} {np.median(e):7.1f} {np.percentile(e, 90):7.1f}   "
              f"{100 * np.mean(e <= 20):5.1f} {100 * np.mean(e <= 50):5.1f} {100 * np.mean(e <= 100):5.1f}")
    if not valid:
        print("\nVALIDITY CHECK FAILED -> the look is void, not scored (see pre-registration).")
        return
    unc = sp > sa
    r95 = np.sqrt(5.991 * (sp ** 2 + sa ** 2))
    cov = float(np.mean(err[~unc] <= r95[~unc]))
    bad = err > 100
    rec = float((bad & unc).sum() / max(1, bad.sum()))
    share = float(unc.mean())
    c1, c2, c3 = cov >= 0.90, rec >= 0.85, share <= 0.50
    testable = int(bad.sum()) >= 20
    verdict = ("FAIL" if not (c1 and c3) or (testable and not c2)
               else "PASS" if testable else "INCONCLUSIVE (< 20 stills over 100 m: recall untestable)")
    print(f"\n(1) coverage {100 * cov:.1f}% >= 90: {c1}  (2) recall {100 * rec:.1f}% >= 85: {c2} "
          f"[{int(bad.sum())} stills > 100 m]  (3) UNCERTAIN {100 * share:.1f}% <= 50: {c3}   VERDICT: {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", default=",".join(FLIGHTS))
    ap.add_argument("--save", default=None, help="write per-still signals + error (npz) here")
    ap.add_argument("--held-out-test", action="store_true", help="the pre-registered held-out test (once)")
    ap.add_argument("--fresh-test", action="store_true", help="the pre-registered fresh AerialVL test (once)")
    a = ap.parse_args()
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    if a.fresh_test:
        fresh_test(calib, nm)
        return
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
