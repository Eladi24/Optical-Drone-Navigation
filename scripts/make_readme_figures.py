#!/usr/bin/env python3
"""README figures (2026-11-29): regenerates docs/images/ from committed run snapshots and the datasets.

  pairs.jpg          drone photo (north-up, the same square the C++ pipeline matches) next to the satellite map at the
                     photo's GPS position -- the cross-domain matching problem in one picture
  live_av2.jpg       the live three-panel view at the end of an AerialVL run (Images/run_snapshots, live C++ VO)
  live_av4.jpg       the same on av4, a flight never used for any design decision
  live_01.jpg        a full UAV-VisLoc survey flight (lawnmower pattern over a city and a river)

    source ../CV_IP/cv_env/bin/activate
    python3 -I scripts/make_readme_figures.py
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import uavvisloc_grid as grid  # noqa: E402

OUT = REPO / "docs" / "images"
SNAP = REPO / "Images" / "run_snapshots"
DATA = REPO / "Datasets" / "UAV_VisLoc_dataset"
TILE = 420   # px per image in pairs.jpg

SNAPSHOTS = {"live_av2.jpg": "split_vlad_xfeat_fp_rc_kfvo_lvo_uavvisloc_av2_navigation.png",
             "live_av4.jpg": "split_vlad_xfeat_fp_rc_kfvo_uavvisloc_av4_navigation.png",
             "live_01.jpg": "split_vlad_xfeat_rc_kfvo_lvo_uavvisloc_01_navigation.png"}
# (flight, row index, map png, map key, coords csv)
PAIRS = [("03", 400, "Images/map_clean_uavvisloc_03.png", "satellite03.tif", grid.COORDS_CSV),
         ("av2", 250, "Images/map_clean_aerialvl_large.png", "aerialvl_large", "Datasets/aerialvl_coordinates_range.csv")]


def satellite_crop(map_img, bounds, lat, lng, size_m):
    lt_lat, lt_lon, rb_lat, rb_lon = bounds
    h, w = map_img.shape[:2]
    mpp_x = (rb_lon - lt_lon) * grid.m_per_deg_lng((lt_lat + rb_lat) / 2) / w
    mpp_y = (lt_lat - rb_lat) * grid.M_PER_DEG_LAT / h
    px, py = (lng - lt_lon) / (rb_lon - lt_lon) * w, (lat - lt_lat) / (rb_lat - lt_lat) * h
    hx, hy = size_m / mpp_x / 2, size_m / mpp_y / 2
    x0, y0 = int(round(px - hx)), int(round(py - hy))
    return map_img[y0:y0 + int(round(2 * hy)), x0:x0 + int(round(2 * hx))]


def label(img, text):
    band = np.full((34, img.shape[1], 3), 30, np.uint8)
    cv2.putText(band, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def pair_row(flight, row_idx, map_png, map_key, coords):
    rows = list(csv.DictReader(open(DATA / flight / f"{flight}.csv", newline="")))
    r = rows[row_idx]
    frame = cv2.imread(str(DATA / flight / "drone" / r["filename"]))
    agl_path = REPO / "CSV Files" / f"agl_uavvisloc_{flight}.csv"
    alt = float(r["height"])
    if agl_path.exists():
        agl = {int(a["Num"]): float(a["AGL"]) for a in csv.DictReader(open(agl_path, newline=""))}
        alt = agl[int(r["num"])]
    gsd = grid.frame_gsd(alt, frame.shape[1])
    size_m = min(300.0, min(frame.shape[:2]) * gsd)    # the frozen 300 m crop, or the footprint when smaller
    drone = grid.make_query(frame, "northup", gsd, size_m / TILE, heading_deg=float(r["Phi1"]), crop_size_m=size_m)
    map_img = cv2.imread(str(REPO / map_png))
    sat = cv2.resize(satellite_crop(map_img, grid.load_bounds(map_key, str(REPO / coords)), float(r["lat"]),
                                    float(r["lon"]), size_m), (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    drone = cv2.resize(drone, (TILE, TILE), interpolation=cv2.INTER_AREA)
    name = "UAV-VisLoc" if not flight.startswith("av") else "AerialVL"
    gap = np.full((TILE + 34, 8, 3), 255, np.uint8)
    return np.hstack([label(drone, f"drone camera ({name}, {size_m:.0f} m)"), gap,
                      label(sat, "satellite map, same spot")])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [pair_row(*p) for p in PAIRS]
    sep = np.full((12, rows[0].shape[1], 3), 255, np.uint8)
    cv2.imwrite(str(OUT / "pairs.jpg"), np.vstack([rows[0], sep, rows[1]]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    for out, src in SNAPSHOTS.items():
        img = cv2.imread(str(SNAP / src))
        s = 1600.0 / img.shape[1]
        img = cv2.resize(img, (1600, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    for p in sorted(OUT.iterdir()):
        print(f"  {p.relative_to(REPO)}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
