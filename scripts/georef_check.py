#!/usr/bin/env python3
"""Visual geo-referencing check for a dataset sequence (CLAUDE.md: "Verify geo-referencing visually before trusting any
number" -- every new flight/map gets one, BEFORE any run).

For each chosen still: the photo rotated north-up exactly as the pipeline does (cv2.getRotationMatrix2D(c, -Phi1, 1),
here on an enlarged canvas so no corner is lost), next to the reference-map crop of the same ground size centred on the
still's GPS position. Both carry a centre crosshair: the same ground feature should sit under both crosses, at the same
scale and orientation. Uses GPS (ground truth) only to place the map crop -- it checks the data, not any result.

    python3 -I scripts/georef_check.py --seq av5 [--frames 1,585,1170]
    -> Images/georef_check/<seq>.png (one row per still)
Works for any sequence in the UAV-VisLoc layout whose map/bounds/GSD are known (AerialVL samples by default).
"""
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
M_LAT = 111320.0


def gsd_of(seq):
    for ln in (REPO / "Datasets/AerialVL/visloc_format/gsd_calibration.txt").read_text().splitlines():
        if ln.split(" ", 1)[0] == seq:
            return float(ln.split("gsd_m_per_px=")[1].split()[0])
    raise SystemExit(f"no GSD calibration for {seq}")


def north_up(img, phi1):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -phi1, 1.0)      # the pipeline's convention
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh))


def cross(img, colour):
    h, w = img.shape[:2]
    cv2.line(img, (w // 2 - 40, h // 2), (w // 2 + 40, h // 2), colour, 3)
    cv2.line(img, (w // 2, h // 2 - 40), (w // 2, h // 2 + 40), colour, 3)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frames", default=None, help="1-based still numbers (default: first, middle, last)")
    ap.add_argument("--map", default="Images/map_clean_aerialvl_large.png")
    ap.add_argument("--bounds", default="Datasets/aerialvl_coordinates_range.csv")
    ap.add_argument("--row-h", type=int, default=520)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(REPO / f"Datasets/UAV_VisLoc_dataset/{a.seq}/{a.seq}.csv", newline="")))
    n = len(rows)
    frames = [int(x) for x in a.frames.split(",")] if a.frames else [1, (n + 1) // 2, n]
    b = next(csv.DictReader(open(REPO / a.bounds, newline="")))
    lt_lat, lt_lon, rb_lat, rb_lon = (float(b[k]) for k in ("LT_lat_map", "LT_lon_map", "RB_lat_map", "RB_lon_map"))
    mp = cv2.imread(str(REPO / a.map))
    mh, mw = mp.shape[:2]
    lat_c = (lt_lat + rb_lat) / 2
    mpp_x = (rb_lon - lt_lon) * M_LAT * math.cos(math.radians(lat_c)) / mw
    mpp_y = (lt_lat - rb_lat) * M_LAT / mh
    gsd = gsd_of(a.seq)

    out_rows = []
    for k in frames:
        r = rows[k - 1]
        photo = cv2.imread(str(REPO / f"Datasets/UAV_VisLoc_dataset/{a.seq}/drone/{r['filename']}"))
        up = north_up(photo, float(r["Phi1"]))
        # Map crop of the same ground extent as the rotated photo's canvas, centred on the GPS position.
        gw_m, gh_m = up.shape[1] * gsd, up.shape[0] * gsd
        cx = (float(r["lon"]) - lt_lon) / (rb_lon - lt_lon) * mw
        cy = (lt_lat - float(r["lat"])) / (lt_lat - rb_lat) * mh
        hw, hh = gw_m / mpp_x / 2, gh_m / mpp_y / 2
        x0, x1, y0, y1 = int(cx - hw), int(cx + hw), int(cy - hh), int(cy + hh)
        crop = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(mw, x1), min(mh, y1)
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mp[sy0:sy1, sx0:sx1]
        H = a.row_h
        left = cross(cv2.resize(up, (int(up.shape[1] * H / up.shape[0]), H)), (180, 40, 200))
        right = cross(cv2.resize(crop, (int(crop.shape[1] * H / crop.shape[0]), H)), (180, 40, 200))
        row = np.hstack([left, np.full((H, 12, 3), 255, np.uint8), right])
        cv2.putText(row, f"{a.seq} still {k}/{n}: photo north-up (left) | map at GPS (right), {gw_m:.0f} x {gh_m:.0f} m",
                    (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(row, f"{a.seq} still {k}/{n}: photo north-up (left) | map at GPS (right), {gw_m:.0f} x {gh_m:.0f} m",
                    (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
        out_rows.append(row)
    W = max(r.shape[1] for r in out_rows)
    sheet = np.vstack([np.hstack([r, np.full((r.shape[0], W - r.shape[1], 3), 255, np.uint8)]) for r in out_rows])
    out = REPO / "Images" / "georef_check" / f"{a.seq}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"wrote {out.relative_to(REPO)} (stills {frames}, GSD {gsd} m/px, map {mpp_x:.3f} x {mpp_y:.3f} m/px)")


if __name__ == "__main__":
    main()
