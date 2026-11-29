#!/usr/bin/env python3
"""Anchor-side signal, step 2 (2026-11-29, DESIGN SET ONLY; INVESTIGATION_LOG "Anchor-Side Signal").

Reads the per-match evidence columns the C++ matcher now logs (RunnerUp_Inliers, RunnerUp_Dist_M, H_Scale, H_Rot_Deg,
H_Aniso; commit 229c35d) and asks which SCALE-FREE feature separates wrong anchors (> 150 m from GPS truth) from correct
ones -- overall, and among STRONG anchors (>= 50 inliers), where the inlier count itself fails (AerialVL decoys).
Features (all causal, per match):
  inliers        baseline
  ru_ratio       runner-up inliers / winner inliers (a strong look-alike elsewhere -> ambiguous)
  aniso          singular-value ratio of the homography's linear part (a correct match is ~ a similarity)
  abs_rot        |rotation| in degrees (frames are pre-rotated north-up, so a correct match is ~0)
  dscale         |log(H_Scale / running median H_Scale of the previous 25 gated anchors)| (expected scale is
                 platform-dependent, so it is compared with the flight's own recent matches -- causal)

  python3 scripts/anchor_evidence_diag.py --flights av2[,01,...]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import FLIGHTS, HELD_OUT  # noqa: E402
from kfvo_uncertainty_diag import auroc  # noqa: E402

# Design flights with anchor-evidence runs: the design set + 06 (moved from held-out 2026-11-29; footprint crops apply).
DESIGN = dict(FLIGHTS, **{"06": ("split_vlad_xfeat_fp_rc", {"half": 10})})
FEATURES = ("inliers", "ru_ratio", "aniso", "abs_rot", "dscale")
SIGN = {"inliers": -1}   # low inliers = suspicious; every other feature: high = suspicious


def load(fl):
    est = DESIGN[fl][0] + "_kfvo_lvo"
    tel = list(csv.DictReader(open(sof.CSV_DIR / f"video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv", newline="")))
    if "H_Scale" not in tel[0]:
        raise SystemExit(f"{fl}: telemetry has no anchor-evidence columns (rerun Main at >= 229c35d)")
    gt = {int(r["Frame"]): (float(r["Lat"]), float(r["Lng"]))
          for r in csv.DictReader(open(sof.CSV_DIR / f"ground_truth_uavvisloc_{fl}.csv", newline=""))}
    rows, hist = [], []
    for r in tel:
        f = int(r["Frame"])
        if r["Measurement_Valid"] != "1" or int(r["Inliers"]) < 16 or f not in gt or not r["H_Scale"]:
            continue
        lat, lng = gt[f]
        e = np.hypot((float(r["Raw_Lat"]) - lat) * sof.M_LAT, (float(r["Raw_Lng"]) - lng) * sof.m_lng(lat))
        sc = float(r["H_Scale"])
        ref = np.median(hist[-25:]) if hist else sc
        hist.append(sc)
        inl = int(r["Inliers"])
        rows.append({"frame": f, "wrong": e > sof.R_AGREE, "err": e, "inliers": inl,
                     "ru_ratio": int(r["RunnerUp_Inliers"]) / inl, "aniso": float(r["H_Aniso"]),
                     "abs_rot": abs(float(r["H_Rot_Deg"])), "dscale": abs(np.log(sc / ref)) if sc > 0 and ref > 0 else 9.0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flights", required=True)
    a = ap.parse_args()
    fls = a.flights.split(",")
    assert not set(fls) & HELD_OUT, "design flights only"
    for fl in fls:
        rows = load(fl)
        w = np.array([r["wrong"] for r in rows])
        X = {k: np.array([r[k] for r in rows], float) * SIGN.get(k, 1) for k in FEATURES}
        strong = np.array([r["inliers"] >= 50 for r in rows])
        print(f"\n=== {fl}: {len(rows)} gated anchors, {w.sum()} wrong ({100 * w.mean():.1f}%); strong (>= 50 inl) "
              f"{strong.sum()}, of which wrong {(w & strong).sum()}")
        print(f"  {'feature':9s} {'AUROC all':>9s} {'AUROC strong':>12s}   correct median / p90     wrong median / p10")
        for k in FEATURES:
            v = X[k] * SIGN.get(k, 1)
            print(f"  {k:9s} {auroc(X[k], w):9.3f} {auroc(X[k][strong], w[strong]):12.3f}   "
                  f"{np.median(v[~w]):8.3f} / {np.percentile(v[~w], 90):8.3f}   "
                  f"{np.median(v[w]) if w.any() else float('nan'):8.3f} / "
                  f"{np.percentile(v[w], 10) if w.any() else float('nan'):8.3f}")


if __name__ == "__main__":
    main()
