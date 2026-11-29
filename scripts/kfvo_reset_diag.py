#!/usr/bin/env python3
"""KF-VO reset diagnostic (2026-11-29, design set only; INVESTIGATION_LOG "KF-VO Wrong-Reset Lock-In").

The live KF-VO (causal_fusion_compare.run_kf_vo) re-initialises to the past-only consensus after RECOVER_AFTER consecutive
chi-square rejections. On fresh av3 that produced km-scale flat plateaus (reset to a WRONG consensus, then the tight
P = sigma_a^2 rejects the correct anchors). This script measures how often that happens on the DESIGN flights and what
distinguishes good resets from bad ones. It changes nothing; it reports per reset:

  err_before  |x - GT| just before the reset        err_after  |consensus - GT|
  class       RESCUE (before > R, after <= R), HARM (before <= R, after > R), WRONG->WRONG, RIGHT->RIGHT (R = R_AGREE)
  votes       support of the winning cluster         reach      max odometry separation of agreeing members (decoy test)
  span_m      odometry path span of the members       dec_guard  does --decoy-guard's cluster choice differ / its error
  plateau     stills until the filter is next within R of GT, and the mean error over them (the cost of the reset)

  python3 scripts/kfvo_reset_diag.py [--flights 01,08]

HELD-OUT TEST of variant P (--held-out-test; PRE-REGISTERED 2026-11-29 in INVESTIGATION_LOG "KF-VO Wrong-Reset Lock-In",
committed before it was ever run). The 7th held-out look. Fixed inputs: anchors 02/05/11 split_vlad_xfeat, 06
split_vlad_xfeat_fp; stills VO + frozen dev calibration (prior steplen); frozen noise_model.json; window +-10 stills.
Base = variant "base" (= causal_fusion_compare.run_kf_vo), candidate = variant "P"; nothing else differs.
PASS iff combined mean(P) < combined mean(base) AND combined median(P) <= combined median(base) + 1.0 m (combined = mean of
per-flight values). Pass -> port P to C++ VoKalmanFilter (user decision on default); fail -> no further held-out look.
Predicted: |delta mean| <= 5 m; flights without resets identical; 06 most likely to move.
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

# Pre-registered held-out inputs (2026-11-29): the same anchor CSVs as the loclin and decoy-guard held-out looks.
HELD_OUT_TEST = {"02": ("split_vlad_xfeat", {"half": 10}), "05": ("split_vlad_xfeat", {"half": 10}),
                 "06": ("split_vlad_xfeat_fp", {"half": 10}), "11": ("split_vlad_xfeat", {"half": 10})}

R = sof.R_AGREE


def cluster_info(ctx, i, guard):
    """Winning cluster at still i from anchors <= i (mirrors local_consensus's selection), plus diagnostics."""
    m = i
    sel = ctx["ga_idx"] <= m
    a_idx, ax, ay = ctx["ga_idx"][sel], ctx["gax"][sel], ctx["gay"][sel]
    p, path_s = ctx["p"][:m + 1], ctx["path_s"][:m + 1]
    if ctx["half_m"] is not None:
        c = np.where(np.abs(path_s[a_idx] - path_s[i]) <= ctx["half_m"])[0]
    else:
        c = np.where(np.abs(a_idx - i) <= ctx["half"])[0]
    if len(c) < sof.MIN_SUPPORT:
        return None
    o = np.column_stack([ax - p[a_idx, 0], ay - p[a_idx, 1]])
    d = np.linalg.norm(o[c][:, None] - o[c][None], axis=2)
    votes = (d <= R).sum(axis=1)
    pc = p[a_idx[c]]
    pd = np.linalg.norm(pc[:, None] - pc[None], axis=2)
    reach = np.where(d <= R, pd, 0.0).max(axis=1)
    b = int(np.argmax(votes))
    members = c[d[b] <= R]
    # best DISJOINT rival: most-voted seed whose offset is > R from the winner's (a member-of-the-same-cluster
    # second place says nothing about ambiguity)
    rival = np.where(d[b] > R, votes, 0)
    newest = a_idx[members].max()
    return {"votes": int(votes[b]), "n_window": len(c), "reach": float(reach[b]),
            "span_m": float(np.ptp(path_s[a_idx[members]])), "second_votes": int(rival.max()),
            "anchor_ages": int(i - newest), "age_m": float(path_s[i] - path_s[newest]),
            "cur_in": bool(d[b][c == np.where(a_idx == i)[0][0]].item() <= R) if (a_idx == i).any() and
            (c == np.where(a_idx == i)[0][0]).any() else False}


def run(ctx, nm, variant="base"):
    """variant: base (= run_kf_vo) | P (reset P from the measured disagreement) | C (reset only if the winning cluster
    contains the triggering anchor) | PC (both)."""
    sa2 = nm["sigma_a"] ** 2
    var = cfc.step_var(ctx, nm)
    G = ctx["G"]
    x, P = G[0].copy(), sa2 * np.eye(2)
    out, consec, resets = np.empty((ctx["n"], 2)), 0, []
    Pvar = np.empty(ctx["n"])                      # per-axis variance of the output (P is isotropic throughout)
    for i in range(ctx["n"]):
        if i > 0:
            x = x + ctx["odo"][i - 1]; P = P + var[i - 1] * np.eye(2)
        z = ctx["gated"].get(i)
        if z is not None:
            r = z - x
            Sm = P + sa2 * np.eye(2)
            if r @ np.linalg.solve(Sm, r) > cfc.CHI2_2_99:
                consec += 1
                if consec >= cfc.RECOVER_AFTER:
                    c, clear = cfc._recover(ctx, i, x)
                    info = (cluster_info(ctx, i, False) or {}) if c is not None else {}
                    if c is not None and "C" in variant and not info.get("cur_in", False):
                        c = None                       # incoherent: the consensus does not explain the trigger
                    if c is not None:
                        sel = ctx["ga_idx"] <= i
                        g = sof.local_consensus(ctx["p"][:i + 1], ctx["ga_idx"][sel], ctx["gax"][sel],
                                                ctx["gay"][sel], half=ctx["half"], path_s=ctx["path_s"][:i + 1],
                                                half_m=ctx["half_m"], only=[i], decoy_guard=True)[i]
                        info.update({"i": i, "err_before": float(np.linalg.norm(x - G[i])),
                                     "err_after": float(np.linalg.norm(c - G[i])),
                                     "anchor_err": float(np.linalg.norm(z - G[i])),
                                     "guard_err": float(np.linalg.norm(g - G[i])) if not np.isnan(g[0]) else None,
                                     "sqrtP_before": float(np.sqrt(P[0, 0]))})
                        resets.append(info)
                        dis2 = float(np.sum((c - x) ** 2))
                        x = c.copy()
                        P = (sa2 + (dis2 / 2 if "P" in variant else 0.0)) * np.eye(2)
                    if clear:
                        consec = 0
            else:
                K = P @ np.linalg.inv(Sm)
                x = x + K @ r; P = (np.eye(2) - K) @ P; consec = 0
        out[i] = x
        Pvar[i] = P[0, 0]
    ctx["_Pvar"] = Pvar
    err = np.linalg.norm(out - G, axis=1)
    for k, rs in enumerate(resets):
        nxt = resets[k + 1]["i"] if k + 1 < len(resets) else ctx["n"]
        seg = err[rs["i"]:nxt]
        ok = np.where(seg <= R)[0]
        rs["plateau_len"] = int(ok[0]) if len(ok) else len(seg)
        rs["plateau_mean"] = float(seg[:max(rs["plateau_len"], 1)].mean())
        # anchors in the plateau: how many were correct (<= R of GT) yet far from the filter (would be rejected)
        idx = [j for j in range(rs["i"] + 1, rs["i"] + rs["plateau_len"] + 1) if j in ctx["gated"]]
        cor = [j for j in idx if np.linalg.norm(ctx["gated"][j] - G[j]) <= R]
        rs["plat_anchors"], rs["plat_correct"] = len(idx), len(cor)
        b, a = rs["err_before"] > R, rs["err_after"] > R
        rs["class"] = {(True, False): "RESCUE", (False, True): "HARM", (True, True): "WRONG->WRONG",
                       (False, False): "RIGHT->RIGHT"}[(b, a)]
    return out, err, resets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", default=",".join(FLIGHTS))
    ap.add_argument("--json", default=None, help="write per-reset rows here")
    ap.add_argument("--variants", default=None, help="comma list of base,P,C,PC: print the score table only")
    ap.add_argument("--held-out-test", action="store_true", help="the pre-registered held-out test of variant P (once)")
    ap.add_argument("--calibration", default=None, help="variant: report covariance calibration (NEES, coverage)")
    a = ap.parse_args()
    calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(cfc.NOISE_PATH))
    allrows = {}
    if a.held_out_test:
        assert set(HELD_OUT_TEST) == set(HELD_OUT) | {"06"}   # the held-out set when this one-shot test ran
        res = {v: {} for v in ("base", "P")}
        hdr = "               mean median     p90   A@20  A@50 A@100  resets"
        for fl, (est, win) in HELD_OUT_TEST.items():
            ctx = cfc.prep(fl, calib, est, win)
            print(f"\n=== held-out {fl} ({est}, n={ctx['n']})\n{hdr}")
            outs = {}
            for v in ("base", "P"):
                o, err, rs = run(ctx, nm, v)
                outs[v] = o
                res[v][fl] = sof.stats(err)
                print(f"  {v:10s}{cfc.fmt(res[v][fl])}  {len(rs):4d}", flush=True)
            print(f"  identical base vs P: {np.array_equal(outs['base'], outs['P'])};  OFFLINE fused "
                  f"{cfc.fmt(cfc.score(ctx, cfc.run_offline(ctx)[1]))}")
        comb = {v: {m: float(np.mean([res[v][f][m] for f in res[v]])) for m in res[v]["02"]} for v in res}
        print(f"\n=== HELD-OUT COMBINED (mean of per-flight values)\n{hdr}")
        for v in res:
            print(f"  {v:10s}{cfc.fmt(comb[v])}")
        c1 = comb["P"]["mean"] < comb["base"]["mean"]
        c2 = comb["P"]["median"] <= comb["base"]["median"] + 1.0
        print(f"\n(1) mean {comb['P']['mean']:.3f} < {comb['base']['mean']:.3f}: {c1}   "
              f"(2) median {comb['P']['median']:.3f} <= {comb['base']['median'] + 1.0:.3f}: {c2}   "
              f"VERDICT: {'PASS' if c1 and c2 else 'FAIL'}")
        return
    if a.calibration:
        # e = x - GT. A consistent filter gives NEES = e'P^-1 e ~ chi2(2): 95% <= 5.99, mean 2. GT here is the GPS still
        # position, and the anchors' own world offset (camera pointing, ~sigma_a) is not in P's state model, so also
        # shown against P + sigma_a^2 I. Ratio = median(|e|) / median radius the model predicts (sqrt(2 ln 2 * var)).
        print("flight  cov       NEES_mean  in95%  in68%   med|e|  pred_med  ratio   p95|e|/pred95")
        tot = {"P": [], "P+sa": [], "e": []}
        for fl in a.flights.split(","):
            ctx = cfc.prep(fl, calib)
            _, err, _ = run(ctx, nm, a.calibration)
            for name, v in (("P", ctx["_Pvar"]), ("P+sa", ctx["_Pvar"] + nm["sigma_a"] ** 2)):
                nees = err ** 2 / v
                pred_med = np.sqrt(2 * np.log(2) * v)
                pred95 = np.sqrt(5.991 * v)
                print(f"  {fl:4s}  {name:5s}  {nees.mean():9.1f}  {100 * np.mean(nees <= 5.991):5.1f}  "
                      f"{100 * np.mean(nees <= 2.279):5.1f}  {np.median(err):7.1f}  {np.median(pred_med):8.1f}  "
                      f"{np.median(err) / np.median(pred_med):5.2f}   {np.percentile(err, 95) / np.percentile(pred95, 95):6.2f}")
                tot[name].append(nees)
            tot["e"].append(err)
        for name in ("P", "P+sa"):
            n = np.concatenate(tot[name])
            print(f"  ALL   {name:5s}  {n.mean():9.1f}  {100 * np.mean(n <= 5.991):5.1f}  {100 * np.mean(n <= 2.279):5.1f}"
                  f"   (pooled stills; ideal 2.0 / 95.0 / 68.0)")
        return
    if a.variants:
        vs = a.variants.split(",")
        res = {v: {} for v in vs}
        for fl in a.flights.split(","):
            ctx = cfc.prep(fl, calib)
            print(f"\n=== {fl}\n                  mean median     p90   A@20  A@50 A@100  resets")
            for v in vs:
                _, err, rs = run(ctx, nm, v)
                res[v][fl] = sof.stats(err)
                print(f"  {v:6s} {cfc.fmt(res[v][fl])}  {len(rs):4d}", flush=True)
        print(f"\n=== COMBINED (mean of per-flight values)\n                  mean median     p90   A@20  A@50 A@100")
        for v in vs:
            comb = {m: float(np.mean([res[v][fl][m] for fl in res[v]])) for m in res[v][next(iter(res[v]))]}
            print(f"  {v:6s} {cfc.fmt(comb)}")
        return
    for fl in a.flights.split(","):
        ctx = cfc.prep(fl, calib)
        _, err, resets = run(ctx, nm)
        allrows[fl] = resets
        s = sof.stats(err)
        print(f"\n=== {fl}: n={ctx['n']} KF-VO {cfc.fmt(s)}  resets={len(resets)}")
        print("    i  class         before  after  anchor guard  votes/win rival reach  span  age age_m cur sqrtP  plateau(len,mean) anc/correct")
        for r in resets:
            ge = "  -  " if r["guard_err"] is None else f"{r['guard_err']:5.0f}"
            print(f"  {r['i']:4d} {r['class']:13s} {r['err_before']:6.0f} {r['err_after']:6.0f} {r['anchor_err']:6.0f} "
                  f"{ge} {r.get('votes', 0):4d}/{r.get('n_window', 0):<4d}{r.get('second_votes', 0):3d} "
                  f"{r.get('reach', 0):6.0f} {r.get('span_m', 0):5.0f} {r.get('anchor_ages', 0):4d} {r.get('age_m', 0):5.0f} "
                  f"{'y' if r.get('cur_in') else 'n':>3s} {r['sqrtP_before']:5.0f}"
                  f"  {r['plateau_len']:4d} {r['plateau_mean']:7.0f}   {r['plat_anchors']:3d}/{r['plat_correct']:<3d}")
        cls = [r["class"] for r in resets]
        print("  summary: " + ", ".join(f"{c} {cls.count(c)}" for c in
                                        ("RESCUE", "HARM", "WRONG->WRONG", "RIGHT->RIGHT")))
    if a.json:
        json.dump(allrows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
