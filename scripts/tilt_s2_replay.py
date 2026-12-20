#!/usr/bin/env python3
"""Item 3, step S2 -- camera-tilt correction of the anchors, LIVE KF-VO replay: the ONE pre-registered look (2026-12-20).

Plan: INVESTIGATION_LOG.md "PLAN (agreed 2026-12-17)"; S1 result "RESULT: tilt correction S1"; rule: "Pre-registration:
tilt correction S2". Design flights with real attitude only (01 03 04 06 08 10). Gain 1.0 (physics; user decision 2026-12-20).

ONE variable: every anchor that enters the live filter -- the gate update AND the recovery consensus -- is replaced by
    drone = anchor - offset,  offset = AGL * (tan(+Kappa) * forward + tan(-Omega) * right), h = Phi1
(c2f_tilt_correction.predicted_offset_en(swap=True, +1, -1), = the user's S0 derivation). Frozen: matches (the runs' own
telemetry), live VO pair logs, the 16-inlier gate, sigma_a and the VO noise model (noise_model.json, fitted on UNcorrected
anchors -- deliberately not refitted), the recovery rule, the blind-start bound, the clear-evidence flag (cut 0.5).

Without --score: checks + the UNCORRECTED baseline only. With --score (and every check passing): the corrected replay,
the pass rule, and the reported-only extras. Run --score exactly once, after the rule is approved and this file committed.

    python3 -I scripts/tilt_s2_replay.py            # checks + baseline
    python3 -I scripts/tilt_s2_replay.py --score    # THE look
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2f_tilt_correction as c2f  # noqa: E402
import causal_fusion_compare as cfc  # noqa: E402
import clear_evidence_flag_design as cef  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402

SCORE = "--score" in sys.argv
FLIGHTS = ["01", "03", "04", "06", "08", "10"]
assert not set(FLIGHTS) & HELD_OUT

# Pass rule (pre-registered; see INVESTIGATION_LOG "Pre-registration: tilt correction S2")
P1_A20_GAIN = 2.0      # pooled live A@20 must rise by >= 2.0 points
G1_MED_WORSE = 2.0     # no flight's live median worse by > 2.0 m
G2_A100_DROP = 1.0     # pooled live A@100 not down by > 1.0 point
G3_MEAN_WORSE = 0.05   # pooled live mean not worse by > 5 %


# ---------------------------------------------------------------- the one variable
def offsets(ctx):
    """Tilt offset (dE, dN) per still, from the still's own sensors; alignment guarded (sensor row = GT row)."""
    tel = c2f.load_telemetry(ctx["fl"])
    sens = [tel[int(v) - 1] for v in ctx["S"]["vid_num"]]
    import csv
    r0 = next(csv.DictReader(open(sof.DATA / ctx["fl"] / f"{ctx['fl']}.csv", newline="")))
    la0, lo0 = float(r0["lat"]), float(r0["lon"])
    chk = np.array([[(t["lon"] - lo0) * sof.m_lng(la0), (t["lat"] - la0) * sof.M_LAT] for t in sens])
    assert np.abs(chk - ctx["G"]).max() < 0.01, f"{ctx['fl']}: sensor rows do not line up with GT rows"
    return np.array([c2f.predicted_offset_en(t, swap=True, s_fwd=+1, s_right=-1) for t in sens])


def corrected(ctx, off):
    """A copy of ctx whose every anchor (gated dict and the consensus arrays) is moved by -offset of its own still."""
    c = dict(ctx)
    d = off[ctx["ga_idx"].astype(int)]
    c["gax"], c["gay"] = ctx["gax"] - d[:, 0], ctx["gay"] - d[:, 1]
    c["gated"] = {int(i): np.array([x, y]) for i, x, y in zip(ctx["ga_idx"], c["gax"], c["gay"])}
    c["raw"] = {i: z - off[i] for i, z in ctx["raw"].items()}
    return c


# ---------------------------------------------------------------- metrics
def errs(ctx, out):
    return sof.scored(ctx["S"], np.linalg.norm(out - ctx["G"], axis=1))     # trusted GT only (06 92-183 excluded)


def table(title, rows, pooled):
    print(f"\n{title}")
    print(f"{'flight':>7} {'stills':>6} {'mean':>7} {'median':>7} {'p90':>7} {'A@20':>6} {'A@50':>6} {'A@100':>6} {'resets':>6}")
    for fl, s in list(rows.items()) + [("pooled", pooled)]:
        print(f"{fl:>7} {s['n']:6d} {s['mean']:7.1f} {s['median']:7.1f} {s['p90']:7.1f} {s['A@20']:6.1f} "
              f"{s['A@50']:6.1f} {s['A@100']:6.1f} {s['resets']:6d}")


def stats(e, resets=0):
    s = sof.stats(e)
    for k in ("A@20", "A@50", "A@100"):
        s[k] *= 100.0                                   # sof.stats gives fractions; the rule is in percentage points
    s["n"], s["resets"] = len(e), resets
    return s


def run_set(flights, nm, use_corrected):
    rows, all_e, flag_rows = {}, [], {}
    for fl, d in flights.items():
        ctx = d["ctx_c"] if use_corrected else d["ctx"]
        out, P, Pc = cef.run_with_pc(ctx, nm, d["ru"])
        e = errs(ctx, out)
        rows[fl], all_e = stats(e, cfc.run_kf_vo(ctx, nm)[1]["resets"]), all_e + [e]
        flag_rows[fl] = cef.per_flight(ctx, out, Pc, nm["sigma_a"])
    return rows, stats(np.concatenate(all_e), sum(r["resets"] for r in rows.values())), flag_rows


# ---------------------------------------------------------------- checks (must all pass before the look)
def checks(flights, nm):
    ok = True
    print("CHECKS")
    for fl, d in flights.items():
        ctx, ctx_c = d["ctx"], d["ctx_c"]
        base = cfc.run_kf_vo(ctx, nm)[0]
        # T1 the replay is the live filter: Python baseline vs the C++ run record (10: its C++ run had v3 on)
        if fl == "10":
            import kfvo_deviation_v3 as v3m
            track = v3m.v3(ctx, nm, json.load(open(v3m.LIVE_PARAMS)))[0]
        else:
            track = base
        t1 = np.linalg.norm(d["cpp"] - track, axis=1).max()
        # T2 zero offset reproduces the baseline exactly (the correction is the only change)
        z = cfc.run_kf_vo(corrected(ctx, np.zeros_like(d["off"])), nm)[0]
        t2 = np.abs(z - base).max()
        # T3 every anchor moved by exactly its own still's offset; anchor count unchanged
        moved = np.column_stack([ctx["gax"] - ctx_c["gax"], ctx["gay"] - ctx_c["gay"]])
        t3 = np.abs(moved - d["off"][ctx["ga_idx"].astype(int)]).max()
        t3n = len(ctx_c["gated"]) == len(ctx["gated"])
        # T4 the flag's positions equal cfc.run_kf_vo on the corrected anchors (flag adds no position change)
        t4 = np.abs(cef.run_with_pc(ctx_c, nm, d["ru"])[0] - cfc.run_kf_vo(ctx_c, nm)[0]).max()
        good = t1 < 1.0 and t2 == 0 and t3 < 1e-9 and t3n and t4 < 1e-9
        ok &= good
        print(f"  {fl}: T1 C++ max dev {t1:.4f} m{' (v3 replay)' if fl == '10' else ''} | T2 zero-offset diff {t2:.1e} | "
              f"T3 anchor move err {t3:.1e}, count {'same' if t3n else 'CHANGED'} | T4 flag pos diff {t4:.1e}  "
              f"{'PASS' if good else 'FAIL'}")
    print("ALL CHECKS PASS" if ok else "SOME CHECK FAILED -- no look")
    return ok


def main():
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    print(f"sigma_a = {nm['sigma_a']:.2f} m (frozen, from uncorrected anchors); gain 1.0; flights {' '.join(FLIGHTS)}")
    flights = {}
    for fl in FLIGHTS:
        est, win = cef.RUNS[fl]
        ctx = cef.load_ctx(fl, calib, est, win)
        tel = cef.telemetry(fl, est)
        off = offsets(ctx)
        flights[fl] = {"ctx": ctx, "ctx_c": corrected(ctx, off), "off": off, "ru": cef.runner_up_ratio(ctx, tel),
                       "cpp": cef.cpp_positions(ctx, tel)}
    if not checks(flights, nm):
        return
    b_rows, b_pool, b_flag = run_set(flights, nm, False)
    table("BASELINE (uncorrected anchors) -- live KF-VO replay", b_rows, b_pool)
    cef.report("BASELINE flag (clear-evidence, cut 0.5)", b_flag)
    if not SCORE:
        print("\nNo --score: corrected replay NOT computed (this is the pre-registered one look).")
        return

    c_rows, c_pool, c_flag = run_set(flights, nm, True)
    table("CORRECTED (tilt, gain 1.0) -- live KF-VO replay", c_rows, c_pool)
    p1 = c_pool["A@20"] - b_pool["A@20"] >= P1_A20_GAIN
    worse = {fl: c_rows[fl]["median"] - b_rows[fl]["median"] for fl in FLIGHTS}
    g1 = all(v <= G1_MED_WORSE for v in worse.values())
    g2 = b_pool["A@100"] - c_pool["A@100"] <= G2_A100_DROP
    g3 = c_pool["mean"] <= (1 + G3_MEAN_WORSE) * b_pool["mean"]
    print("\nPASS RULE")
    print(f"  P1 pooled A@20 {b_pool['A@20']:.1f} -> {c_pool['A@20']:.1f} (need >= +{P1_A20_GAIN})  {'ok' if p1 else 'FAIL'}")
    print(f"  G1 per-flight median change (m): " + ", ".join(f"{k} {v:+.1f}" for k, v in worse.items())
          + f"  (none > +{G1_MED_WORSE})  {'ok' if g1 else 'FAIL'}")
    print(f"  G2 pooled A@100 {b_pool['A@100']:.1f} -> {c_pool['A@100']:.1f} (drop <= {G2_A100_DROP})  {'ok' if g2 else 'FAIL'}")
    print(f"  G3 pooled mean {b_pool['mean']:.1f} -> {c_pool['mean']:.1f} (<= +{100*G3_MEAN_WORSE:.0f} %)  {'ok' if g3 else 'FAIL'}")
    passed = p1 and g1 and g2 and g3
    print(f"  ==> {'PASS' if passed else 'FAIL (correction not adopted; no tuning)'}")
    print("\n--- reported, not gating ---")
    cef.report("CORRECTED flag (clear-evidence, cut 0.5)", c_flag)


if __name__ == "__main__":
    main()
