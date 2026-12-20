#!/usr/bin/env python3
"""Item 3, step S1 -- camera-tilt correction of the map anchors, ANCHOR LEVEL, report only (2026-12-20).

Plan: INVESTIGATION_LOG.md "PLAN (agreed 2026-12-17)". Design flights with real attitude only (01 03 04 06 08 10).
Nothing here is tuned or adopted: it measures whether the physics offset (gain 1.0, no fitting) moves the anchors on
CORRECT crops towards the drone, before the one pre-registered live replay (S2).

An anchor is the homography position of the IMAGE CENTRE; GPS is the DRONE; image_centre = drone + offset with
    offset = AGL * (tan(+Kappa) * forward + tan(-Omega) * right),  forward = (sin h, cos h), right = (cos h, -sin h), h = Phi1
(convention chosen on flight 01 in Nov for c2f; the stills-VO calibration W found it independently). The geometry is
c2f_tilt_correction.predicted_offset_en(swap=True, s_fwd=+1, s_right=-1); the user's own derivation
(notebooks/tilt_offset_step1.py, check C6) matches it to 0.0 m on every design still.

Reported per flight (correct anchors = gated, >= 16 inliers, uncorrected error <= 150 m, trusted GT; the SAME set before
and after):
  median / mean / p90 / A@10 / A@20 before -> after, share of anchors that got closer;
  SIGN CONTROL: the same offset ADDED instead of subtracted (must be worse if the convention is right);
  diagnostic LS gains (residual on predicted offset; total, forward, right) -- reported, never applied;
  body-frame mean residual along / across the flight direction after correction, and the GPS-vs-shutter delay that
  would explain the along-track part at the flight's median speed (the timing hypothesis, Q3 of the S0 notebook).

    python3 -I scripts/tilt_anchor_s1.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c2f_tilt_correction as c2f  # noqa: E402
import causal_fusion_compare as cfc  # noqa: E402
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import HELD_OUT  # noqa: E402

# Current live run records (re-centred matches; the filter changes since do not touch matches).
RUNS = {"01": "split_vlad_xfeat_rc_kfvo_lvo", "03": "split_vlad_xfeat_rc_kfvo_lvo", "04": "split_vlad_xfeat_rc_kfvo_lvo",
        "06": "split_vlad_xfeat_fp_rc_kfvo_lvo", "08": "split_vlad_xfeat_rc_kfvo_lvo",
        "10": "split_vlad_xfeat_fp_rc_kfvo_lvo_dev"}
assert not set(RUNS) & HELD_OUT, "held-out flights must never enter this report"
CORRECT_M = 150.0


def flight_data(fl, est):
    S = sof.load_flight(fl, est)
    tel = c2f.load_telemetry(fl)
    G = np.column_stack([S["gx"], S["gy"]])
    # Alignment guard (frame-numbering bug class): the sensor row of still i must be the GT row of still i.
    sens = [tel[int(v) - 1] for v in S["vid_num"]]
    r0 = next(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
    la0, lo0 = float(r0["lat"]), float(r0["lon"])
    chk = np.array([[(t["lon"] - lo0) * sof.m_lng(la0), (t["lat"] - la0) * sof.M_LAT] for t in sens])
    assert np.abs(chk - G).max() < 0.01, f"{fl}: sensor rows do not line up with GT rows"
    assert np.abs(np.array([t["agl"] for t in sens]) - S["alt"]).max() < 1e-6, f"{fl}: AGL source differs from the VO's"

    keep = S["a_inl"] >= cfc.MIN_INL
    idx = S["a_idx"][keep].astype(int)
    A = np.column_stack([S["ax"][keep], S["ay"][keep]])
    off = np.array([c2f.predicted_offset_en(sens[i], swap=True, s_fwd=+1, s_right=-1) for i in idx])
    h = np.radians([sens[i]["phi1"] for i in idx])
    fwd, right = np.column_stack([np.sin(h), np.cos(h)]), np.column_stack([np.cos(h), -np.sin(h)])
    r = A - G[idx]                                       # anchor minus drone, uncorrected
    sel = (np.linalg.norm(r, axis=1) <= CORRECT_M) & S["gt_ok"][idx]
    step = np.linalg.norm(np.diff(G, axis=0), axis=1)
    dt = np.diff(S["t"])
    speed = float(np.median(step[dt > 0] / dt[dt > 0]))
    return dict(r=r[sel], off=off[sel], fwd=fwd[sel], right=right[sel], speed=speed, n_gated=int(keep.sum()))


def summarise(e):
    return dict(med=np.median(e), mean=e.mean(), p90=np.percentile(e, 90), a10=100 * np.mean(e <= 10),
                a20=100 * np.mean(e <= 20))


def ls_gain(y, x):
    return float((y * x).sum() / (x * x).sum())


def report(name, d):
    r, off, f, rt = d["r"], d["off"], d["fwd"], d["right"]
    e0 = np.linalg.norm(r, axis=1)
    e1 = np.linalg.norm(r - off, axis=1)                 # corrected: drone = anchor - offset
    e_sign = np.linalg.norm(r + off, axis=1)             # sign control: wrong sign
    b, a, s = summarise(e0), summarise(e1), summarise(e_sign)
    g = ls_gain((r * off).sum(1), np.ones(len(r))) / ls_gain((off * off).sum(1), np.ones(len(r)))
    g_f = ls_gain((r * f).sum(1), (off * f).sum(1))
    g_r = ls_gain((r * rt).sum(1), (off * rt).sum(1))
    rc = r - off
    along, cross = (rc * f).sum(1).mean(), (rc * rt).sum(1).mean()
    print(f"{name:>6} {len(r):>5} | {b['med']:5.1f} -> {a['med']:5.1f} ({a['med'] - b['med']:+5.1f}) | "
          f"{b['mean']:5.1f} -> {a['mean']:5.1f} | {b['p90']:5.1f} -> {a['p90']:5.1f} | "
          f"{b['a10']:4.1f} -> {a['a10']:4.1f} | {b['a20']:4.1f} -> {a['a20']:4.1f} | "
          f"{100 * np.mean(e1 < e0):4.1f}% | {s['med']:5.1f} | {g:4.2f} {g_f:4.2f} {g_r:4.2f} | "
          f"{along:+5.1f} {cross:+5.1f} | {along / d['speed']:+5.2f}s @ {d['speed']:4.1f}")


def main():
    print("S1: anchors on correct crops (<= 150 m before correction), physics offset, gain 1.0, no fitting")
    print(f"{'flight':>6} {'n':>5} | {'median before->after':>20} | {'mean':>14} | {'p90':>14} | {'A@10 %':>12} | "
          f"{'A@20 %':>12} | {'closer':>5} | {'WRONG':>5} | {'LS gain':>14} | {'along cross':>11} | {'implied delay':>13}")
    print(f"{'':>6} {'':>5} | {'':>20} | {'':>14} | {'':>14} | {'':>12} | {'':>12} | {'':>6} | {'sign':>5} | "
          f"{'all fwd right':>14} | {'(m, after)':>11} | {'(along/speed)':>13}")
    pool = {k: [] for k in ("r", "off", "fwd", "right")}
    speeds = []
    for fl, est in RUNS.items():
        d = flight_data(fl, est)
        report(fl, d)
        for k in pool:
            pool[k].append(d[k])
        speeds.append(d["speed"])
    P = {k: np.concatenate(v) for k, v in pool.items()}
    P["speed"] = float(np.median(speeds))
    report("pooled", P)
    print("WRONG sign = median with the offset ADDED (control: must be worse than 'before' if the convention is right).")
    print("LS gain = least-squares scale of the residual on the predicted offset (diagnostic only; 1.0 = physics).")
    print("along/cross = mean body-frame residual after correction (+along = anchor ahead of the GPS position).")


if __name__ == "__main__":
    main()
