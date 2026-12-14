#!/usr/bin/env python3
"""Causal fusion comparison (INVESTIGATION_LOG "Causal Fusion Comparison", pre-registered 2026-11-26).

How much of the offline consensus result is hindsight, and which CAUSAL estimator should replace the live C++ Kalman?
Design set only (fusion_tail_diag.FLIGHTS); held-out flights are refused. Every candidate sees the same inputs: the
anchors (Raw_* / Inliers of Measurement_Valid rows of the existing C++ telemetry CSVs) and the replayed VO odometry
(predict_steps, prior "steplen", frozen calibration), causally: the estimate at still i uses stills <= i (+ L for a lag).

Candidates: 0 RAW, 1 KF-CPP (Python replica of the live C++ Kalman), 2 KF-VO, 3 PF-VO, 4 CONS-L (L = 0/1/3/10),
5 OFFLINE (today's default fusion, the ceiling).

  python3 scripts/causal_fusion_compare.py --validate   # V1-V3 + Phase A noise model (writes noise_model.json)
  python3 scripts/causal_fusion_compare.py --compare    # all candidates (needs the frozen noise_model.json)
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import stills_odometry_fusion as sof  # noqa: E402
from fusion_tail_diag import FLIGHTS, HELD_OUT  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CSV_DIR = REPO / "CSV Files"
OUT = REPO / "Images" / "causal_fusion"
NOISE_PATH = OUT / "noise_model.json"

MIN_INL, GATE_R, R_AGREE = 16, 100.0, sof.R_AGREE
BLIND_VMAX = 30.0         # m/s, blind-start variance bound (step_var); 0 = previous behaviour (2026-12-14)
CHI2_2_99 = 9.21          # chi-square, 2 dof, 99%
RECOVER_AFTER = sof.MIN_SUPPORT   # consecutive rejected anchors before the consensus re-init check
N_PARTICLES = 2000
LAGS = (0, 1, 3, 10)
# Recorded loclin design-set table (INVESTIGATION_LOG 2026-11-24 "Step A"): mean / median / p90 m (V2)
RECORDED_OFFLINE = {"01": (41.2, 25.6, 94.7), "03": (21.1, 18.6, 33.1), "04": (32.4, 30.0, 55.3),
                    "08": (360.2, 76.8, 966.7), "10": (95.8, 56.3, 229.0), "av1": (126.2, 24.0, 481.7),
                    "av2": (18.6, 18.5, 24.7)}
MAP_BOUNDS = {"uavvisloc": (REPO / "Datasets/UAV_VisLoc_dataset/satellite_ coordinates_range.csv", "satellite{f}.tif"),
              "aerialvl": (REPO / "Datasets/aerialvl_coordinates_range.csv", "aerialvl_large")}


# ------------------------------------------------------------------ inputs
def map_bounds(fl):
    path, key = MAP_BOUNDS["aerialvl" if fl.startswith("av") else "uavvisloc"]
    key = key.format(f=fl)
    for r in csv.DictReader(open(path, newline="")):
        if r["mapname"] == key:
            return tuple(float(r[k]) for k in ("LT_lat_map", "LT_lon_map", "RB_lat_map", "RB_lon_map"))
    raise KeyError(key)


def map_area_m2(fl):
    lt_lat, lt_lon, rb_lat, rb_lon = map_bounds(fl)
    c = math.radians((lt_lat + rb_lat) / 2)
    return abs(rb_lon - lt_lon) * 111320.0 * math.cos(c) * abs(lt_lat - rb_lat) * 111320.0


# Fresh AerialVL test flights: VO replay export + the C++ check only (never part of the design comparison).
TEST_FLIGHTS = {"av3": ("split_vlad_xfeat_fp_rc", {"half_m": 870.0}),
                "av4": ("split_vlad_xfeat_fp_rc", {"half_m": 870.0})}


def prep(fl, calib, est=None, win=None):
    if est is None:
        est, win = FLIGHTS[fl]
    S = sof.load_flight(fl, est)
    G = np.column_stack([S["gx"], S["gy"]])
    odo = sof.predict_steps(S, calib, prior="steplen")
    p = sof.dead_reckon(odo)
    path_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(odo, axis=1))])
    keep = S["a_inl"] >= MIN_INL
    ctx = {"fl": fl, "est": est, "S": S, "G": G, "n": len(G), "odo": odo, "p": p, "path_s": path_s,
           "half": win.get("half", sof.HALF_WIN), "half_m": win.get("half_m"),
           "raw": {int(i): np.array([x, y]) for i, x, y in zip(S["a_idx"], S["ax"], S["ay"])},
           "ga_idx": S["a_idx"][keep], "gax": S["ax"][keep], "gay": S["ay"][keep], "ga_inl": S["a_inl"][keep]}
    ctx["gated"] = {int(i): np.array([x, y]) for i, x, y in zip(ctx["ga_idx"], ctx["gax"], ctx["gay"])}
    return ctx


def score(ctx, out):
    return sof.stats(sof.scored(ctx["S"], np.linalg.norm(out - ctx["G"], axis=1)))


# ------------------------------------------------------------------ consensus (causal truncation)
def cons_at(ctx, i, m):
    """Consensus at still i using only anchors/odometry of stills <= m (NaN if none)."""
    sel = ctx["ga_idx"] <= m
    est = sof.local_consensus(ctx["p"][:m + 1], ctx["ga_idx"][sel], ctx["gax"][sel], ctx["gay"][sel],
                              half=ctx["half"], path_s=ctx["path_s"][:m + 1], half_m=ctx["half_m"], only=[i])
    return est[i]


def run_offline(ctx):
    est = sof.local_consensus(ctx["p"], ctx["ga_idx"], ctx["gax"], ctx["gay"], half=ctx["half"],
                              path_s=ctx["path_s"], half_m=ctx["half_m"])
    return est, sof.gate_and_fill(est, ctx["p"], ctx["ga_idx"], ctx["gax"], ctx["gay"], ctx["n"], GATE_R, fill="bridge")


def run_cons_lag(ctx, L):
    n, G, p = ctx["n"], ctx["G"], ctx["p"]
    out = np.empty((n, 2))
    for i in range(n):
        c = cons_at(ctx, i, min(i + L, n - 1))
        if not np.isnan(c[0]):
            a = ctx["gated"].get(i)
            out[i] = a if a is not None and np.linalg.norm(a - c) <= GATE_R else c
        else:
            out[i] = G[0] if i == 0 else out[i - 1] + (p[i] - p[i - 1])
    return out


# ------------------------------------------------------------------ 0 RAW
def run_raw(ctx):
    out = np.empty((ctx["n"], 2))
    for i in range(ctx["n"]):
        a = ctx["raw"].get(i)
        out[i] = a if a is not None else (ctx["G"][0] if i == 0 else out[i - 1])
    return out


# ------------------------------------------------------------------ 1 KF-CPP (replica of the live C++ loop)
def run_kf_cpp(ctx):
    """DroneKalmanFilter (KalmanFilter.cpp) + VideoProcessing.cpp's update branch, in degrees, every telemetry row.
    Returns (per-still output in the metric frame, per-frame check rows vs the CSV's Filtered_* / Outlier_Rejected)."""
    fl, est = ctx["fl"], ctx["est"]
    lt_lat, _, rb_lat, _ = map_bounds(fl)
    mlat = 111320.0
    mlng = 111320.0 * math.cos(math.radians((lt_lat + rb_lat) / 2))
    times = {int(r["Frame"]): float(r["Time_Sec"])
             for r in csv.DictReader(open(CSV_DIR / f"telemetry_uavvisloc_{fl}.csv", newline=""))}
    gt_rows = list(csv.DictReader(open(CSV_DIR / f"ground_truth_uavvisloc_{fl}.csv", newline="")))
    g0 = min(gt_rows, key=lambda r: int(r["Frame"]))
    tel = list(csv.DictReader(open(CSV_DIR / f"video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv", newline="")))

    def aniso(nm, k):
        return np.diag([nm / mlat ** 2, nm / mlng ** 2, nm / mlat ** 2, nm / mlng ** 2][:k])
    Q = aniso(1.0, 4)
    H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    x = np.array([float(g0["Lat"]), float(g0["Lng"]), 0.0, 0.0])
    P = np.eye(4)
    have, last, consec = False, 0.0, 0
    frame_out, checks = {}, []
    for r in tel:
        f = int(r["Frame"])
        t = times[f]
        dt = (t - last) if have else 1.0 / 5.0   # first frame: C++ frame_skip (1) / nominal fps (DatasetVideoAssembler kNominalFps = 5)
        last, have = t, True
        F = np.eye(4); F[0, 2] = dt; F[1, 3] = dt
        x = F @ x; P = F @ P @ F.T + Q          # OpenCV predict(): statePost = statePre
        rejected = False
        if r["Measurement_Valid"] == "1":
            z = np.array([float(r["Raw_Lat"]), float(r["Raw_Lng"])])
            conf = min(1.0, 0.3 + (int(r["Inliers"]) / 30.0) * 0.7)
            innov = math.hypot((z[0] - x[0]) * mlat, (z[1] - x[1]) * mlng)
            thr = 150.0 if conf > 0.7 else (80.0 if conf > 0.5 else 50.0)
            if innov > thr and conf < 0.7:
                rejected = True
                consec += 1
                if consec >= 10:                 # stuck reset: initialize(raw) -- P is NOT reset
                    x = np.array([z[0], z[1], 0.0, 0.0]); consec = 0
            else:
                R = aniso(20.0 / (conf + 0.1), 2)
                Sm = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(Sm)
                x = x + K @ (z - H @ x)
                P = P - K @ H @ P
                consec = 0
        frame_out[f] = x[:2].copy()
        dev = math.hypot((x[0] - float(r["Filtered_Lat"])) * mlat, (x[1] - float(r["Filtered_Lng"])) * mlng)
        checks.append((f, dev, rejected, r["Outlier_Rejected"] == "1"))
    # metric frame of load_flight: origin = the flight CSV's first row, m_lng at that latitude
    rows0 = next(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
    lat0, lng0 = float(rows0["lat"]), float(rows0["lon"])
    ml = sof.m_lng(lat0)
    out = np.empty((ctx["n"], 2))
    for i, fn in enumerate(ctx["S"]["vid_num"]):
        v = frame_out.get(int(fn) - 1)
        if v is None:
            out[i] = ctx["G"][0] if i == 0 else out[i - 1]
        else:
            out[i] = [(v[1] - lng0) * ml, (v[0] - lat0) * sof.M_LAT]
    return out, checks


# ------------------------------------------------------------------ Phase A noise model
def fit_step_model(u, e):
    """ML fit of per-axis sigma^2 = (k u)^2 + s0^2 to 2-D step errors e (isotropic Gaussian)."""
    e2 = (e ** 2).sum(axis=1)

    def nll(th):
        k, s0 = np.exp(th)
        v = (k * u) ** 2 + s0 ** 2
        return float(np.sum(np.log(v) + e2 / (2 * v)))
    r = minimize(nll, x0=np.log([0.1, 5.0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6})
    k, s0 = np.exp(r.x)
    return {"k": float(k), "s0": float(s0), "n": int(len(u))}


def phase_a(ctxs):
    err_c, n_in, n_all, U, E, OK = [], 0, 0, [], [], []
    for ctx in ctxs.values():
        G = ctx["G"]
        e = np.column_stack([ctx["gax"], ctx["gay"]]) - G[ctx["ga_idx"]]
        d = np.linalg.norm(e, axis=1)
        err_c.append(e[d <= R_AGREE]); n_in += int((d <= R_AGREE).sum()); n_all += len(d)
        U.append(np.linalg.norm(ctx["odo"], axis=1)); E.append(ctx["odo"] - np.diff(G, axis=0))
        OK.append(ctx["S"]["vo_ok"])
    ec = np.vstack(err_c)
    U, E, OK = np.concatenate(U), np.vstack(E), np.concatenate(OK)
    return {"sigma_a": float(np.sqrt((ec ** 2).sum(axis=1).mean() / 2)), "p_in": n_in / n_all,
            "n_anchors": n_all, "n_correct": n_in,
            "vo_ok": fit_step_model(U[OK], E[OK]), "vo_fail": fit_step_model(U[~OK], E[~OK]),
            "rho_out": {fl: 1.0 / map_area_m2(fl) for fl in ctxs},
            "flights": list(ctxs), "min_inliers": MIN_INL,
            "note": "Phase A of the 2026-11-26 causal-fusion pre-registration; frozen before candidates 2-4 run"}


# ------------------------------------------------------------------ 2 KF-VO / 3 PF-VO
def step_var(ctx, nm):
    u = np.linalg.norm(ctx["odo"], axis=1)
    ok = ctx["S"]["vo_ok"]
    vk, vf = nm["vo_ok"], nm["vo_fail"]
    var = np.where(ok, (vk["k"] * u) ** 2 + vk["s0"] ** 2, (vf["k"] * u) ** 2 + vf["s0"] ** 2)
    if BLIND_VMAX > 0:
        # Blind-start bound (2026-12-14; C++ VoStepModel mirrors it): before the first ok pair a ZERO step (causal live
        # rule) gets max(vo_fail var, v^2/4 (T_to^2 - T_from^2)), T = seconds since still 0, which telescopes to
        # (v T)^2 / 4 = a uniform disc of radius v T. Non-zero steps (the offline whole-flight-median prior) are unchanged.
        first = int(np.argmax(ok)) if ok.any() else len(ok)
        T = ctx["S"]["t"] - ctx["S"]["t"][0]
        blind = (np.arange(len(u)) < first) & (u == 0)
        add = BLIND_VMAX ** 2 / 4 * (T[1:] ** 2 - T[:-1] ** 2)
        var = np.where(blind, np.maximum(var, add), var)
    return var


def _recover(ctx, i, xhat):
    """Shared recovery rule: returns (new_position or None, clear_counter)."""
    c = cons_at(ctx, i, i)
    if np.isnan(c[0]):
        return None, False
    return (c if np.linalg.norm(c - xhat) > R_AGREE else None), True


def run_kf_vo(ctx, nm):
    sa2 = nm["sigma_a"] ** 2
    var = step_var(ctx, nm)
    x, P = ctx["G"][0].copy(), sa2 * np.eye(2)
    out, consec, stats_ = np.empty((ctx["n"], 2)), 0, {"rejected": 0, "resets": 0}
    for i in range(ctx["n"]):
        if i > 0:
            x = x + ctx["odo"][i - 1]; P = P + var[i - 1] * np.eye(2)
        z = ctx["gated"].get(i)
        if z is not None:
            r = z - x
            Sm = P + sa2 * np.eye(2)
            if r @ np.linalg.solve(Sm, r) > CHI2_2_99:
                stats_["rejected"] += 1; consec += 1
                if consec >= RECOVER_AFTER:
                    c, clear = _recover(ctx, i, x)
                    if c is not None:
                        x, P = c.copy(), sa2 * np.eye(2); stats_["resets"] += 1
                    if clear:
                        consec = 0
            else:
                K = P @ np.linalg.inv(Sm)
                x = x + K @ r; P = (np.eye(2) - K) @ P; consec = 0
        out[i] = x
    return out, stats_


def run_pf_vo(ctx, nm, seed=0):
    rng = np.random.default_rng(seed)
    sa, sa2 = nm["sigma_a"], nm["sigma_a"] ** 2
    p_in, rho = nm["p_in"], nm["rho_out"][ctx["fl"]]
    var = step_var(ctx, nm)
    N = N_PARTICLES
    X = ctx["G"][0] + rng.normal(0, sa, (N, 2)); w = np.full(N, 1.0 / N)
    out, consec, stats_ = np.empty((ctx["n"], 2)), 0, {"rejected": 0, "resets": 0, "resamples": 0}
    for i in range(ctx["n"]):
        if i > 0:
            X = X + ctx["odo"][i - 1] + rng.normal(0, math.sqrt(var[i - 1]), (N, 2))
        z = ctx["gated"].get(i)
        if z is not None:
            mu = w @ X
            C = np.cov(X.T, aweights=w) + sa2 * np.eye(2)
            r = z - mu
            rejected = r @ np.linalg.solve(C, r) > CHI2_2_99
            d2 = ((X - z) ** 2).sum(axis=1)
            w = w * (p_in * np.exp(-d2 / (2 * sa2)) / (2 * math.pi * sa2) + (1 - p_in) * rho)
            w /= w.sum()
            if 1.0 / np.sum(w ** 2) < N / 2:      # systematic resampling
                pos = (rng.random() + np.arange(N)) / N
                idx = np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)
                X, w = X[idx], np.full(N, 1.0 / N); stats_["resamples"] += 1
            if rejected:
                stats_["rejected"] += 1; consec += 1
                if consec >= RECOVER_AFTER:
                    c, clear = _recover(ctx, i, w @ X)
                    if c is not None:
                        X, w = c + rng.normal(0, sa, (N, 2)), np.full(N, 1.0 / N); stats_["resets"] += 1
                    if clear:
                        consec = 0
            else:
                consec = 0
        out[i] = w @ X
    return out, stats_


# ------------------------------------------------------------------ main
def fmt(s):
    return (f"{s['mean']:7.1f} {s['median']:6.1f} {s['p90']:7.1f}  "
            f"{100 * s['A@20']:5.1f} {100 * s['A@50']:5.1f} {100 * s['A@100']:5.1f}")


def validate(ctxs, calib):
    ok_all = True
    print("V1  KF-CPP replica vs C++ Filtered_* (max dev m, decision mismatches, A@50 replica / CSV-Filtered)")
    for fl, ctx in ctxs.items():
        out, checks = run_kf_cpp(ctx)
        dev = max(c[1] for c in checks)
        mism = sum(c[2] != c[3] for c in checks)
        # A@50 of the CSV's own Filtered column, same still mapping
        tel = {int(r["Frame"]): r for r in csv.DictReader(open(
            CSV_DIR / f"video_telemetry_{ctx['est']}_uavvisloc_uavvisloc_{fl}.csv", newline=""))}
        rows0 = next(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
        lat0, lng0 = float(rows0["lat"]), float(rows0["lon"]); ml = sof.m_lng(lat0)
        csv_out = np.array([[(float(tel[int(fn) - 1]["Filtered_Lng"]) - lng0) * ml,
                             (float(tel[int(fn) - 1]["Filtered_Lat"]) - lat0) * sof.M_LAT]
                            if int(fn) - 1 in tel else [np.nan, np.nan] for fn in ctx["S"]["vid_num"]])
        good = ~np.isnan(csv_out[:, 0])
        a_rep = np.mean(np.linalg.norm(out[good] - ctx["G"][good], axis=1) <= 50)
        a_csv = np.mean(np.linalg.norm(csv_out[good] - ctx["G"][good], axis=1) <= 50)
        passed = dev <= 1.0 and mism == 0
        ok_all &= passed
        print(f"  {fl:4s} frames {len(checks):4d}  max dev {dev:8.4f} m  mismatches {mism:3d}  "
              f"A@50 {100 * a_rep:5.1f} / {100 * a_csv:5.1f}  {'PASS' if passed else 'FAIL'}")
    print("V2  OFFLINE vs recorded loclin table (mean / median / p90 m)")
    for fl, ctx in ctxs.items():
        _, fused = run_offline(ctx)
        s = score(ctx, fused)
        got = (s["mean"], s["median"], s["p90"])
        passed = all(abs(round(g, 1) - r) <= 0.1 for g, r in zip(got, RECORDED_OFFLINE[fl]))
        ok_all &= passed
        print(f"  {fl:4s} {got[0]:7.2f} {got[1]:6.2f} {got[2]:7.2f}   recorded {RECORDED_OFFLINE[fl]}  "
              f"{'PASS' if passed else 'FAIL'}")
    print("V3  truncated consensus at L >= n == offline consensus array")
    for fl, ctx in ctxs.items():
        est, _ = run_offline(ctx)
        trunc = np.array([cons_at(ctx, i, ctx["n"] - 1) for i in range(ctx["n"])])
        passed = np.array_equal(np.isnan(est), np.isnan(trunc)) and np.allclose(
            np.nan_to_num(est), np.nan_to_num(trunc), atol=1e-9, rtol=0)
        ok_all &= passed
        print(f"  {fl:4s} covered {np.mean(~np.isnan(est[:, 0])) * 100:5.1f}%  {'PASS' if passed else 'FAIL'}")
    nm = phase_a(ctxs)
    OUT.mkdir(parents=True, exist_ok=True)
    if NOISE_PATH.exists():
        print(f"\nPhase A: {NOISE_PATH} already exists (frozen) -- not overwritten. Recomputed values for comparison:")
    else:
        json.dump(nm, open(NOISE_PATH, "w"), indent=2)
        print(f"\nPhase A noise model written (frozen): {NOISE_PATH}")
    print(json.dumps({k: v for k, v in nm.items() if k != "rho_out"}, indent=2))
    print("rho_out (1/m^2):", {k: f"{v:.3e}" for k, v in nm["rho_out"].items()})
    print("\nALL VALIDITY CHECKS PASS" if ok_all else "\nVALIDITY CHECK FAILURE -- do not read any result")
    return ok_all


def compare(ctxs):
    nm = json.load(open(NOISE_PATH))
    names = ["RAW", "KF-CPP", "KF-VO", "PF-VO"] + [f"CONS-{L}" for L in LAGS] + ["OFFLINE"]
    res = {k: {} for k in names}
    extra = {}
    for fl, ctx in ctxs.items():
        res["RAW"][fl] = score(ctx, run_raw(ctx))
        res["KF-CPP"][fl] = score(ctx, run_kf_cpp(ctx)[0])
        o, st = run_kf_vo(ctx, nm); res["KF-VO"][fl] = score(ctx, o); extra[f"KF-VO {fl}"] = st
        o, st = run_pf_vo(ctx, nm, 0); res["PF-VO"][fl] = score(ctx, o); extra[f"PF-VO {fl}"] = st
        extra[f"PF-VO seeds {fl}"] = [score(ctx, run_pf_vo(ctx, nm, s)[0]) for s in range(1, 5)]
        for L in LAGS:
            res[f"CONS-{L}"][fl] = score(ctx, run_cons_lag(ctx, L))
        res["OFFLINE"][fl] = score(ctx, run_offline(ctx)[1])
        print(f"  done {fl}", flush=True)
    hdr = "               mean median     p90   A@20  A@50 A@100"
    for fl in ctxs:
        print(f"\n=== {fl} ({ctxs[fl]['est']})\n{hdr}")
        for k in names:
            print(f"  {k:10s} {fmt(res[k][fl])}")
    print(f"\n=== COMBINED (mean over {len(ctxs)} flights of per-flight values)\n{hdr}")
    comb = {}
    for k in names:
        comb[k] = {m: float(np.mean([res[k][fl][m] for fl in ctxs])) for m in res[k][next(iter(ctxs))]}
        print(f"  {k:10s} {fmt(comb[k])}")
    json.dump({"per_flight": res, "combined": comb, "extra": extra, "noise_model": nm},
              open(OUT / "summary.json", "w"), indent=2)
    print(f"\nwritten {OUT / 'summary.json'}")


# ------------------------------------------------------------------ C++ port: VO replay export + check
def flight_cfg(fl):
    if fl in HELD_OUT:
        raise SystemExit("held-out flights are refused")
    return FLIGHTS.get(fl) or TEST_FLIGHTS[fl]


def export_replay(fl, calib, nm):
    """CSV Files/vo_replay_uavvisloc_<fl>.csv for the C++ VoKalmanFilter: per still i >= 1 the VO world step from
    still i-1 (predict_steps, prior steplen -- past values only) and its variance from the frozen noise model."""
    est, win = flight_cfg(fl)
    ctx = prep(fl, calib, est, win)
    var = step_var(ctx, nm)
    half_m = ctx["half_m"] if ctx["half_m"] is not None else -1.0
    path = CSV_DIR / f"vo_replay_uavvisloc_{fl}.csv"
    with open(path, "w", newline="") as f:
        f.write(f"# sigma_a={float(nm['sigma_a'])!r}, chi2={CHI2_2_99!r}, r_agree={R_AGREE!r}, min_inliers={MIN_INL}, "
                f"min_support={sof.MIN_SUPPORT}, recover_after={RECOVER_AFTER}, half_stills={ctx['half']}, "
                f"half_m={half_m!r}\n")
        f.write("Frame,dE,dN,Var\n")
        for i in range(1, ctx["n"]):
            f.write(f"{int(ctx['S']['vid_num'][i]) - 1},{float(ctx['odo'][i - 1][0])!r},{float(ctx['odo'][i - 1][1])!r},{float(var[i - 1])!r}\n")
    print(f"  wrote {path} ({ctx['n'] - 1} steps, window "
          f"{'+-%.0f m' % half_m if half_m >= 0 else '+-%d stills' % ctx['half']})")


def check_cpp(fl, calib, nm):
    """C++ `_kfvo` run vs the Python KF-VO on the SAME anchors (that run's Raw_*/Inliers), per still; plus scores."""
    est, win = flight_cfg(fl)
    ctx = prep(fl, calib, est + "_kfvo", win)
    py, _ = run_kf_vo(ctx, nm)
    rows0 = next(csv.DictReader(open(sof.DATA / fl / f"{fl}.csv", newline="")))
    lat0, lng0 = float(rows0["lat"]), float(rows0["lon"]); ml = sof.m_lng(lat0)
    def col(e, lat_col, lng_col):
        tel = {int(r["Frame"]): r for r in csv.DictReader(open(
            CSV_DIR / f"video_telemetry_{e}_uavvisloc_uavvisloc_{fl}.csv", newline=""))}
        return np.array([[(float(tel[int(v) - 1][lng_col]) - lng0) * ml, (float(tel[int(v) - 1][lat_col]) - lat0) * sof.M_LAT]
                         for v in ctx["S"]["vid_num"]])
    cpp = col(est + "_kfvo", "Filtered_Lat", "Filtered_Lng")
    old = col(est, "Filtered_Lat", "Filtered_Lng")
    # invalid rows carry the previous FILTERED position in Raw_* (estimator fallback), so compare valid rows only
    valid = np.array([r["Measurement_Valid"] == "1" for r in sorted(csv.DictReader(open(
        CSV_DIR / f"video_telemetry_{est}_uavvisloc_uavvisloc_{fl}.csv", newline="")), key=lambda r: int(r["Frame"]))])
    vmask = np.array([valid[int(v) - 1] for v in ctx["S"]["vid_num"]])
    raw_same = np.allclose(col(est + "_kfvo", "Raw_Lat", "Raw_Lng")[vmask], col(est, "Raw_Lat", "Raw_Lng")[vmask],
                           atol=1e-9, rtol=0)
    dev = np.linalg.norm(cpp - py, axis=1).max()
    print(f"\n=== {fl}: C++ KF-VO vs Python KF-VO max dev {dev:.4f} m ({'PASS' if dev <= 1.0 else 'FAIL'} <= 1 m); "
          f"raw matches identical to the previous run: {raw_same}")
    print("               mean median     p90   A@20  A@50 A@100")
    print(f"  {'RAW':10s} {fmt(score(ctx, run_raw(ctx)))}")
    print(f"  {'old live':10s} {fmt(score(ctx, old))}")
    print(f"  {'KF-VO C++':10s} {fmt(score(ctx, cpp))}")
    print(f"  {'OFFLINE':10s} {fmt(score(ctx, run_offline(ctx)[1]))}")
    return dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--flights", default=",".join(FLIGHTS))
    ap.add_argument("--export-replay", default=None, help="comma list (design or av3/av4)")
    ap.add_argument("--check-cpp", default=None, help="comma list: compare the C++ _kfvo run with Python KF-VO")
    a = ap.parse_args()
    if a.export_replay or a.check_cpp:
        calib, nm = json.load(open(sof.CALIB_PATH)), json.load(open(NOISE_PATH))
        for fl in (a.export_replay or "").split(","):
            if fl:
                export_replay(fl, calib, nm)
        for fl in (a.check_cpp or "").split(","):
            if fl:
                check_cpp(fl, calib, nm)
        return
    fls = a.flights.split(",")
    assert not (set(fls) & HELD_OUT), "held-out flights are not part of the design set"
    assert set(fls) <= set(FLIGHTS), f"unknown flights {set(fls) - set(FLIGHTS)}"
    calib = json.load(open(sof.CALIB_PATH))
    ctxs = {fl: prep(fl, calib) for fl in fls}
    if a.validate:
        validate(ctxs, calib)
    if a.compare:
        if not NOISE_PATH.exists():
            sys.exit("run --validate first (Phase A noise model must be frozen before the comparison)")
        compare(ctxs)


if __name__ == "__main__":
    main()
