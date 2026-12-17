"""(c) step 2 -- the "clear-evidence" UNCERTAIN flag, pre-registered design run (DESIGN SET ONLY).

Pre-registration: INVESTIGATION_LOG.md "Pre-registration: (c) step 2" (approved 2026-12-17). Frozen copy of the study
notebook (notebooks/pc_flag_step1.py, Part B = the Pc recursion written by the user) committed BEFORE the one scored run.

  python3 scripts/clear_evidence_flag_design.py            # plumbing + correctness checks only
  python3 scripts/clear_evidence_flag_design.py --score    # the one pre-registered look (only if every check passes)

How this file works
  PART A  plumbing (given): loads the nine design flights, their gated anchors and each anchor's runner-up ratio.
  PART B  the filter (given) with FIVE TODOs where Pc goes. Positions must not change -- you only ADD lines.
  PART C  correctness checks (given). They run every time. All four must say PASS.
  PART D  the score (given). It is the ONE pre-registered look: it runs only when SCORE = True AND every check passed.
          Do not flip SCORE until we have both reviewed PART B and the checks. A fail closes the rule (no tuning).

The rule in one paragraph (the pre-registration's words, slightly unpacked)
  P  = the filter's own variance (per axis; P is always sigma^2 * I here, so the scalar P[0, 0] is all of it).
  Pc = the variance you would have if only CLEAR anchors counted as evidence.
       clear anchor   : RunnerUp_Inliers / Inliers < 0.5 (the winning crop beat the second-best crop by 2x or more)
  every step             : Pc grows by exactly what P grows by (the VO step variance, blind-start bound included)
  accepted CLEAR anchor  : Pc = (1 - k)^2 * Pc + k^2 * sigma_a^2,  k = P / (P + sigma_a^2) with P taken BEFORE the update
  accepted AMBIGUOUS one : Pc unchanged
  rejected anchor        : Pc unchanged
  reset to the consensus : Pc = max(Pc, sigma_a^2)   (P itself becomes sigma_a^2)
  start                  : Pc = P
  flag                   : UNCERTAIN iff sqrt(Pc) > sigma_a; otherwise TRACKING with r95 = sqrt(5.991 * (Pc + sigma_a^2))
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import causal_fusion_compare as cfc  # noqa: E402
import kfvo_uncertainty_diag as kud  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402

SCORE = "--score" in sys.argv   # the one look; scoring also requires every check in PART C to pass
CUT = 0.5              # declared 2026-11-29, never tuned
CHI2_95 = 5.991        # 2-D chi-square 95% (for r95)

# ============================================================================ PART A: plumbing (given)
UAV, AV = {"half": 10}, {"half_m": 870.0}
RUNS = {"01": ("split_vlad_xfeat_rc_kfvo_lvo", UAV), "03": ("split_vlad_xfeat_rc_kfvo_lvo", UAV),
        "04": ("split_vlad_xfeat_rc_kfvo_lvo", UAV), "06": ("split_vlad_xfeat_fp_rc_kfvo_lvo", UAV),
        "08": ("split_vlad_xfeat_rc_kfvo_lvo", UAV), "10": ("split_vlad_xfeat_fp_rc_kfvo_lvo_dev", UAV),
        "av2": ("split_vlad_xfeat_fp_rc_kfvo_lvo", AV), "av5": ("split_vlad_xfeat_fp_rc_kfvo_lvo", AV),
        "av6": ("split_vlad_xfeat_fp_rc_kfvo_lvo", AV)}
# 10's C++ run had v3 (compass deviation) ON. Its matches do not depend on the filter, so they are reused and the filter
# is replayed here with v3 OFF. Check C4 therefore compares 10's C++ track with a v3 REPLAY (kfvo_deviation_v3.v3).
assert not set(RUNS) & HELD_OUT, "held-out flights must never enter this notebook"


def load_ctx(fl, calib, est, win):
    """The run's own anchors AND its own live VO pair log (stills_vo_live_*.csv), i.e. exactly what the C++ saw."""
    vo_csv, sof.VO_CSV = sof.VO_CSV, "stills_vo_live_uavvisloc_{f}.csv"
    try:
        return kud.prep_live(fl, calib, est, win)
    finally:
        sof.VO_CSV = vo_csv


def telemetry(fl, est):
    return {int(r["Frame"]): r for r in csv.DictReader(open(
        sof.CSV_DIR / f"video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv", newline=""))}


def runner_up_ratio(ctx, tel):
    """{still index: RunnerUp_Inliers / Inliers} for every gated anchor (inliers >= 16)."""
    return {i: float(tel[int(ctx["S"]["vid_num"][i]) - 1]["RunnerUp_Inliers"]) /
               float(tel[int(ctx["S"]["vid_num"][i]) - 1]["Inliers"]) for i in ctx["gated"]}


def cpp_positions(ctx, tel):
    """The C++ live filter's output (Filtered_Lat/Lng) in the same local metres frame as ctx['G']."""
    fl = ctx["fl"]
    rows0 = next(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
    lat0, lng0 = float(rows0["lat"]), float(rows0["lon"])
    ml = sof.m_lng(lat0)
    return np.array([[(float(tel[int(v) - 1]["Filtered_Lng"]) - lng0) * ml,
                      (float(tel[int(v) - 1]["Filtered_Lat"]) - lat0) * sof.M_LAT] for v in ctx["S"]["vid_num"]])


# ============================================================================ PART B: the filter -- YOUR Pc
def run_with_pc(ctx, nm, ru, cut=CUT, reduction=False):
    """cfc.run_kf_vo, unchanged, plus Pc. Returns (positions n x 2, P per still, Pc per still).

    reduction=True is ONLY for check C3: the reset then sets Pc = sigma_a^2 exactly (like P) instead of max(Pc, ...).
    """
    sa2 = nm["sigma_a"] ** 2
    var = cfc.step_var(ctx, nm)                      # VO step variance per step (blind-start bound included)
    x, P = ctx["G"][0].copy(), sa2 * np.eye(2)
    n = ctx["n"]
    out, P_hist, Pc_hist = np.empty((n, 2)), np.empty(n), np.empty(n)
    consec = 0

    # TODO 1 -- start Pc (a plain float, not a matrix). The NaN placeholder makes checks C2/C3 FAIL until you do.
    Pc = P[0, 0]  # start Pc = P (the filter's own variance)
    
    for i in range(n):
        if i > 0:
            x = x + ctx["odo"][i - 1]
            P = P + var[i - 1] * np.eye(2)
            # TODO 2 -- predict: Pc grows by the same step variance as P.
            Pc = Pc + var[i - 1]  

        z = ctx["gated"].get(i)                       # an anchor (match with >= 16 inliers) at this still, or None
        if z is not None:
            r = z - x
            Sm = P + sa2 * np.eye(2)
            if r @ np.linalg.solve(Sm, r) > cfc.CHI2_2_99:          # REJECTED by the gate
                consec += 1
                if consec >= cfc.RECOVER_AFTER:
                    c, clear = cfc._recover(ctx, i, x)
                    if c is not None:                                # RESET to the consensus
                        x, P = c.copy(), sa2 * np.eye(2)
                        # TODO 4 -- reset: Pc = max(Pc, sigma_a^2); in reduction mode Pc = sigma_a^2 exactly.
                        Pc = max(Pc, sa2) if not reduction else sa2
                    if clear:
                        consec = 0
            else:                                                    # ACCEPTED
                # TODO 3 -- the clear-anchor update. Two things to get right:
                #   (a) k must use P from BEFORE the update below (so compute it here, above the next lines).
                #   (b) only when ru[i] < cut. An ambiguous accepted anchor leaves Pc alone.
                
                K = P @ np.linalg.inv(Sm)
                x = x + K @ r
                P = (np.eye(2) - K) @ P
                # TODO 3b: only update Pc if the anchor is clear (ru[i] < cut)
                if ru[i] < cut:
                    Pc = (1 - K[0, 0]) ** 2 * Pc + K[0, 0] ** 2 * sa2  # update Pc for clear anchors
                consec = 0
        out[i] = x
        P_hist[i], Pc_hist[i] = P[0, 0], Pc
    return out, P_hist, Pc_hist


def flag(Pc, sigma_a):
    """Returns (uncertain: bool array, r95: array in metres). Both one value per still."""
    # TODO 5 -- the rule's last line: UNCERTAIN iff sqrt(Pc) > sigma_a; r95 = sqrt(5.991 * (Pc + sigma_a^2)).
    uncertain = np.sqrt(Pc) > sigma_a
    r95 = np.sqrt(CHI2_95 * (Pc + sigma_a ** 2))
    return uncertain, r95


# QUESTIONS for you (answer in a comment here; we discuss them before SCORE = True)
# Q1. The update for Pc is (1-k)^2 Pc + k^2 sigma_a^2, but P's own update is the shorter (1-k) P. Show that the two agree
#     when Pc = P (that is what check C3 tests). Then: why would (1-k) Pc be WRONG for Pc when Pc > P?
#     Hint: the gain k is optimal for P, not for Pc. What does a gain that is too small do to the variance of a blend?
# Q2. Why must k come from P (the gain the filter really applied), not from Pc?
# Q3. Which wrong anchor can this flag still not catch? (Your prediction of where the design run could fail.)


# ============================================================================ PART C: correctness checks (given)
def checks(flights, nm):
    sa2, ok = nm["sigma_a"] ** 2, True
    print("PART C  correctness checks (before any score)")
    print(f"{'flight':>7} {'C1 pos=KF-VO':>13} {'C2 Pc>=P':>9} {'C3 reduce':>10} {'C4 C++ max dev':>15}")
    for fl, d in flights.items():
        ctx, nm_, ru = d["ctx"], nm, d["ru"]
        out, P, Pc = run_with_pc(ctx, nm_, ru)
        ref = cfc.run_kf_vo(ctx, nm_)[0]
        c1 = np.allclose(out, ref, atol=1e-9, rtol=0)
        c2 = bool(np.all(Pc >= P - 1e-9 * sa2))
        _, P_r, Pc_r = run_with_pc(ctx, nm_, ru, cut=np.inf, reduction=True)
        c3 = np.allclose(Pc_r, P_r, rtol=1e-9, atol=1e-9 * sa2)
        if fl == "10":                                         # its C++ run had v3 on: compare with a v3 replay
            import kfvo_deviation_v3 as v3m
            track = v3m.v3(ctx, nm_, json.load(open(v3m.LIVE_PARAMS)))[0]
        else:
            track = out
        dev = np.linalg.norm(d["cpp"] - track, axis=1).max()
        c4, c4s = dev < 1.0, f"{dev:.4f} m" + (" (v3)" if fl == "10" else "")
        ok &= c1 and c2 and c3 and c4
        print(f"{fl:>7} {'PASS' if c1 else 'FAIL':>13} {'PASS' if c2 else 'FAIL':>9} {'PASS' if c3 else 'FAIL':>10} "
              f"{c4s + (' PASS' if c4 else ' FAIL'):>15}")
    print("ALL CHECKS PASS" if ok else "SOME CHECK FAILED -- fix PART B before anything else")
    return ok


# ============================================================================ PART D: the one look (given)
def per_flight(ctx, out, Pc, sigma_a):
    g = ctx["S"]["gt_ok"]                                      # 06 frames 92-183 excluded (label defect)
    err = np.linalg.norm(out - ctx["G"], axis=1)[g]
    unc, r95 = flag(Pc, sigma_a)
    unc, r95 = unc[g], r95[g]
    bad, trk = err > 100, ~unc
    # episodes of error > 100 m: stills until the first UNCERTAIN inside the episode (missed if none)
    delays, missed, j = [], 0, 0
    while j < len(bad):
        if bad[j]:
            k = j
            while k < len(bad) and bad[k]:
                k += 1
            hit = np.flatnonzero(unc[j:k])
            (delays.append(int(hit[0])) if len(hit) else None)
            missed += 0 if len(hit) else 1
            j = k
        else:
            j += 1
    return {"n": len(err), "n_bad": int(bad.sum()),
            "cov": np.mean(err[trk] <= r95[trk]) if trk.any() else np.nan,
            "recall": np.mean(unc[bad]) if bad.sum() >= 20 else np.nan,
            "recall_any": np.mean(unc[bad]) if bad.any() else np.nan,
            "unc": np.mean(unc), "prec": np.mean(bad[unc]) if unc.any() else np.nan,
            "delay_med": np.median(delays) if delays else np.nan, "missed_ep": missed, "episodes": len(delays) + missed}


def report(name, rows):
    print(f"\n{name}")
    print(f"{'flight':>7} {'stills':>6} {'>100m':>6} {'cov':>6} {'recall':>7} {'UNC':>6} {'prec':>6} {'delay':>6} "
          f"{'missed ep':>10}")
    for fl, s in rows.items():
        rec = s["recall"] if not np.isnan(s["recall"]) else s["recall_any"]
        tag = "" if not np.isnan(s["recall"]) else "*"
        print(f"{fl:>7} {s['n']:6d} {s['n_bad']:6d} {100*s['cov']:6.1f} {100*rec:6.1f}{tag:1} {100*s['unc']:6.1f} "
              f"{100*s['prec']:6.1f} {s['delay_med']:6.1f} {s['missed_ep']:4d}/{s['episodes']:<4d}")
    cov = np.nanmean([s["cov"] for s in rows.values()])
    rec = np.nanmean([s["recall"] for s in rows.values()])
    unc = np.mean([s["unc"] for s in rows.values()])
    print(f"{'mean':>7} {'':6} {'':6} {100*cov:6.1f} {100*rec:6.1f}  {100*unc:6.1f}   (* = fewer than 20 stills > 100 m: "
          f"shown, not in the recall mean)")
    return cov, rec, unc


def score(flights, nm):
    sa = nm["sigma_a"]
    rows, rows_sqrtp = {}, {}
    for fl, d in flights.items():
        out, P, Pc = run_with_pc(d["ctx"], nm, d["ru"])
        rows[fl] = per_flight(d["ctx"], out, Pc, sa)
        rows_sqrtp[fl] = per_flight(d["ctx"], out, P, sa)
    cov, rec, unc = report("PART D  the clear-evidence flag (pre-registered, cut 0.5)", rows)
    passed = cov >= 0.90 and rec >= 0.85 and unc <= 0.50
    print(f"\nPASS RULE: coverage {100*cov:.1f} >= 90 {'ok' if cov >= .9 else 'FAIL'};  recall {100*rec:.1f} >= 85 "
          f"{'ok' if rec >= .85 else 'FAIL'};  UNCERTAIN {100*unc:.1f} <= 50 {'ok' if unc <= .5 else 'FAIL'}"
          f"  ==>  {'PASS' if passed else 'FAIL (rule closed, no tuning)'}")
    print("\n--- reported, not gating ---")
    report("closed sqrtP rule, same flights (side by side)", rows_sqrtp)
    for c in (0.4, 0.6):
        rc = {}
        for fl, d in flights.items():
            out, P, Pc = run_with_pc(d["ctx"], nm, d["ru"], cut=c)
            rc[fl] = per_flight(d["ctx"], out, Pc, sa)
        report(f"cut {c} (never used to choose)", rc)
    d = flights["av6"]                                         # av6's tail = its last quarter
    out, P, Pc = run_with_pc(d["ctx"], nm, d["ru"])
    err = np.linalg.norm(out - d["ctx"]["G"], axis=1)
    unc, _ = flag(Pc, sa)
    q = np.arange(len(err)) >= 3 * len(err) // 4
    tail_bad = q & (err > 100) & d["ctx"]["S"]["gt_ok"]
    print(f"\nav6 last quarter: {int(tail_bad.sum())} stills > 100 m, UNCERTAIN on {100*np.mean(unc[tail_bad]):.1f}%")
    return passed


# ============================================================================ main
if __name__ == "__main__":
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    print(f"sigma_a = {nm['sigma_a']:.2f} m, cut = {CUT}")
    flights = {}
    for fl, (est, win) in RUNS.items():
        ctx = load_ctx(fl, calib, est, win)
        tel = telemetry(fl, est)
        flights[fl] = {"ctx": ctx, "ru": runner_up_ratio(ctx, tel), "cpp": cpp_positions(ctx, tel)}
        amb = np.mean([v >= CUT for v in flights[fl]["ru"].values()])
        print(f"  {fl:>4}: {ctx['n']:5d} stills, {len(ctx['gated']):4d} anchors, ambiguous {100*amb:4.1f}% of ALL anchors "
              f"(accepted + rejected; the log's 2-26% is of accepted ones)")
    all_ok = checks(flights, nm)
    if SCORE and all_ok:
        score(flights, nm)
    elif SCORE:
        print("SCORE requested but a check failed: not scoring.")
    else:
        print("\nNo --score: no score computed (this is the pre-registered one look).")
