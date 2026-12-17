#!/usr/bin/env python3
"""Wrong-reset lock-in diagnostic on LIVE inputs (2026-12-17; DESIGN SET ONLY; report only, nothing adopted).

av8's exit-test tail (stills 1321-1384, up to 846 m) began with a KF-VO reset onto a wrong causal consensus. This replays
the live filter (clear_evidence_flag_design.run_with_pc == causal_fusion_compare.run_kf_vo, on each run's own anchors,
runner-up counts and C++ live VO pair log) and reports:
  PART 1  av8 timeline around its resets: per still with an anchor (and every 5th without), error, gate decision, anchor
          error, runner-up ratio (clear < 0.5), sqrtP / sqrtPc / flag, VO ok
  PART 2  anatomy of every reset on --focus: the winning consensus cluster (local_consensus's selection, as
          kfvo_reset_diag.cluster_info): members with their error vs GPS, inliers, runner-up ratio; the triggering anchors
  PART 3  every reset on all design flights: class (RESCUE / HARM / WRONG->WRONG / RIGHT->RIGHT, R = 150 m) vs the share of
          CLEAR anchors among the winning cluster's members, and the flag state at the reset
Question behind PART 3 (a hypothesis, NOT a rule): would requiring clear evidence in the consensus have separated
harmful resets from rescues? Any answer here is in-sample and earns at most a pre-registered design test.

  python3 scripts/reset_lockin_diag.py [--focus av8] [--from 1280]
"""
import argparse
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

R = sof.R_AGREE
UAV, AV = {"half": 10}, {"half_m": 870.0}
FLIGHTS = {**d.RUNS, "av7": (None, AV), "av8": (None, AV)}


def members_at(ctx, i):
    """Winning cluster at still i from anchors <= i: indices into ctx['ga_idx'] (local_consensus's selection)."""
    sel = np.flatnonzero(ctx["ga_idx"] <= i)
    a_idx, ax, ay = ctx["ga_idx"][sel], ctx["gax"][sel], ctx["gay"][sel]
    p, ps = ctx["p"], ctx["path_s"]
    c = (np.flatnonzero(np.abs(ps[a_idx] - ps[i]) <= ctx["half_m"]) if ctx["half_m"] is not None
         else np.flatnonzero(np.abs(a_idx - i) <= ctx["half"]))
    if len(c) < sof.MIN_SUPPORT:
        return None, None
    o = np.column_stack([ax - p[a_idx, 0], ay - p[a_idx, 1]])
    dd = np.linalg.norm(o[c][:, None] - o[c][None], axis=2)
    votes = (dd <= R).sum(axis=1)
    b = int(np.argmax(votes))
    mem = sel[c[dd[b] <= R]]
    rival = int(np.where(dd[b] > R, votes, 0).max()) if len(c) else 0
    return mem, rival


def replay(ctx, nm, ru):
    """run_with_pc with per-still event records (positions asserted equal to run_kf_vo by the caller)."""
    sa2 = nm["sigma_a"] ** 2
    var = cfc.step_var(ctx, nm)
    x, P, Pc, consec = ctx["G"][0].copy(), sa2, sa2, 0
    n = ctx["n"]
    out, sP, sPc = np.empty((n, 2)), np.empty(n), np.empty(n)
    ev, resets, trig = {}, [], []
    for i in range(n):
        if i > 0:
            x = x + ctx["odo"][i - 1]; P += var[i - 1]; Pc += var[i - 1]
        z = ctx["gated"].get(i)
        if z is not None:
            r = z - x
            if r @ r / (P + sa2) > cfc.CHI2_2_99:
                consec += 1; trig.append(i); ev[i] = "rej"
                if consec >= cfc.RECOVER_AFTER:
                    c, clear = cfc._recover(ctx, i, x)
                    if c is not None:
                        resets.append({"i": i, "err_before": float(np.linalg.norm(x - ctx["G"][i])),
                                       "err_after": float(np.linalg.norm(c - ctx["G"][i])),
                                       "sqrtP": float(np.sqrt(P)), "sqrtPc": float(np.sqrt(Pc)),
                                       "trig": trig[-cfc.RECOVER_AFTER:]})
                        x, P, Pc = c.copy(), sa2, max(Pc, sa2); ev[i] = "RESET"
                    if clear:
                        consec = 0
            else:
                k = P / (P + sa2)
                x = x + k * r; P = (1 - k) * P
                if ru[i] < d.CUT:
                    Pc = (1 - k) ** 2 * Pc + k * k * sa2
                consec = 0; trig = []; ev[i] = "acc"
        out[i], sP[i], sPc[i] = x, np.sqrt(P), np.sqrt(Pc)
    return out, sP, sPc, ev, resets


def load(fl, calib):
    est, win = FLIGHTS[fl]
    est = est or kud.fresh_estimator(fl)
    ctx = d.load_ctx(fl, calib, est, win)
    tel = d.telemetry(fl, est)
    ru = d.runner_up_ratio(ctx, tel)
    inl = {i: int(tel[int(ctx["S"]["vid_num"][i]) - 1]["Inliers"]) for i in ctx["gated"]}
    return ctx, ru, inl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--focus", default="av8")
    ap.add_argument("--from", dest="start", type=int, default=1280)
    a = ap.parse_args()
    assert not set(FLIGHTS) & HELD_OUT
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    sa = nm["sigma_a"]

    rows = []
    for fl in FLIGHTS:
        ctx, ru, inl = load(fl, calib)
        out, sP, sPc, ev, resets = replay(ctx, nm, ru)
        assert np.allclose(out, cfc.run_kf_vo(ctx, nm)[0], atol=1e-6), fl
        G, err = ctx["G"], np.linalg.norm(out - ctx["G"], axis=1)
        for rs in resets:
            mem, rival = members_at(ctx, rs["i"])
            gi = ctx["ga_idx"]
            m_err = [float(np.linalg.norm(ctx["gated"][int(gi[k])] - G[int(gi[k])])) for k in mem] if mem is not None else []
            m_clr = [ru[int(gi[k])] < d.CUT for k in mem] if mem is not None else []
            b, af = rs["err_before"] > R, rs["err_after"] > R
            rs.update({"fl": fl, "n_mem": len(m_err), "clear_share": float(np.mean(m_clr)) if m_clr else np.nan,
                       "n_clear": int(np.sum(m_clr)), "mem_correct": int(np.sum(np.array(m_err) <= R)), "rival": rival,
                       "class": {(True, False): "RESCUE", (False, True): "HARM", (True, True): "WRONG->WRONG",
                                 (False, False): "RIGHT->RIGHT"}[(b, af)],
                       "unc": rs["sqrtPc"] > sa})
            rows.append(rs)
            if fl == a.focus:
                print(f"\n=== PART 2  {fl} reset at still {rs['i']}: error {rs['err_before']:.0f} m before -> "
                      f"{rs['err_after']:.0f} m after (consensus); sqrtP {rs['sqrtP']:.0f}, sqrtPc {rs['sqrtPc']:.0f} m "
                      f"({'UNCERTAIN' if rs['unc'] else 'TRACKING'}); disjoint rival cluster {rival} votes")
                print("    trigger anchors (rejected): " + ", ".join(
                    f"{t} err {np.linalg.norm(ctx['gated'][t] - G[t]):.0f} m ru {ru[t]:.2f}" for t in rs["trig"]))
                print("    winning cluster members:  still  err_m  inliers  ru    clear")
                for k in (mem if mem is not None else []):
                    s = int(gi[k])
                    print(f"                              {s:5d} {np.linalg.norm(ctx['gated'][s] - G[s]):6.0f} "
                          f"{inl[s]:7d}  {ru[s]:.2f}  {'yes' if ru[s] < d.CUT else 'no'}")
        if fl == a.focus:
            vo = ctx["S"]["vo_ok"]
            print(f"\n=== PART 1  {fl} timeline from still {a.start} (anchors: acc / rej / RESET; every 5th still otherwise)")
            print("  still   err_m  event  anchor_err  ru    sqrtP  sqrtPc  flag  vo_ok")
            for i in range(a.start, ctx["n"]):
                e = ev.get(i)
                if e is None and i % 5:
                    continue
                ae = f"{np.linalg.norm(ctx['gated'][i] - G[i]):9.0f}" if i in ctx["gated"] else "        -"
                r_ = f"{ru[i]:.2f}" if i in ru else "  - "
                okv = "" if i == 0 else ("ok" if vo[i - 1] else "FAIL")
                print(f"  {i:5d} {err[i]:7.0f}  {e or '':5s} {ae}  {r_}  {sP[i]:6.0f}  {sPc[i]:6.0f}  "
                      f"{'UNC' if sPc[i] > sa else 'trk'}   {okv}")

    print("\n=== PART 3  every reset on the design flights (live inputs; R = 150 m)")
    print("  class          n   clear share of winning cluster (median, range)   UNCERTAIN at reset   members correct")
    for cl in ("RESCUE", "RIGHT->RIGHT", "WRONG->WRONG", "HARM"):
        g = [r for r in rows if r["class"] == cl]
        if not g:
            print(f"  {cl:13s} {0:3d}")
            continue
        cs = np.array([r["clear_share"] for r in g])
        print(f"  {cl:13s} {len(g):3d}   {np.nanmedian(cs):.2f} ({np.nanmin(cs):.2f}-{np.nanmax(cs):.2f})"
              f"{'':27s}{np.mean([r['unc'] for r in g]) * 100:5.0f} %          "
              f"{np.mean([r['mem_correct'] / max(1, r['n_mem']) for r in g]) * 100:5.0f} %")
    print("\n  per reset: flight still class err_before->after  members(clear)  correct  rival  flag")
    for r in rows:
        print(f"  {r['fl']:4s} {r['i']:5d} {r['class']:13s} {r['err_before']:6.0f} -> {r['err_after']:6.0f}   "
              f"{r['n_mem']:3d} ({r['n_clear']:3d})   {r['mem_correct']:3d}   {r['rival']:3d}   "
              f"{'UNC' if r['unc'] else 'trk'}")


if __name__ == "__main__":
    main()
