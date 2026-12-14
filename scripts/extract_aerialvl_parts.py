#!/usr/bin/env python3
"""
Extract the complete files from a SUBSET of AerialVL's byte-split VAL.zip parts, without the
full 58 GB download.

AerialVL (huggingface.co/datasets/hmf21/AerialVL, CC BY 4.0) ships its sequence data as
images/VAL/VAL.zip.001..027: ONE ZIP64 archive cut into 2^31-byte pieces (not a multi-disk zip,
so every offset in the central directory is absolute). The central directory sits at the end,
in the last part (027). Any member whose bytes lie entirely inside a single downloaded part can
therefore be read directly: local header at (offset - part_base), then the deflated payload.

Known layout (parsed 2026-11-17): part 001 = geo_referenced_map/ (large + small GeoTIFF) +
639 frames of long_trajtr/2023-03-16-18-04-01; part 027 = the last 498 frames of
short_trajtr/2023-03-18-16-55-37. Frames are named @<UTC ms>@<lon>@<lat>@.png.

Parts 019-021 (2026-11-24): short_trajtr/2023-03-11-11-48-35 (922 frames, midday) and
short_trajtr/2023-03-16-16-58-43 (501 frames, 17:02 local) -- the av3/av4 fresh test.

Full index (parsed from the central directory 2026-12-01; local time = UTC+8; all inside the large map):
    sequence                           frames  GB    parts  start             path    project name / status
    long_trajtr/2023-03-16-18-04-01      1322  3.76   1-2   03-16 18:06 dusk  5.0 km  av1 (design; only part 1 used: 639 fr)
    long_trajtr/2023-03-18-12-18-25      1170  4.53   2-4   03-18 12:21       4.4 km  av5 (fresh, sealed 2026-12-01)
    long_trajtr/2023-03-18-12-47-05      1385  5.29   4-7   03-18 12:49       5.2 km  fresh, SEALED 2026-12-14 (Phase 4 exit test)
    long_trajtr/2023-03-18-14-38-32      2111  8.45   7-11  03-18 14:42       8.1 km  unused
    long_trajtr/2023-03-18-15-01-14      1889  7.35  11-14  03-18 15:04       6.9 km  unused
    long_trajtr/2023-03-18-15-40-18      2603 10.31  14-19  03-18 15:43       9.9 km  unused
    short_trajtr/2023-03-11-11-48-35      922  3.17  19-20  03-11 11:51       2.7 km  av3 (fresh look done 2026-11-24)
    short_trajtr/2023-03-16-16-58-43      501  1.94  20-21  03-16 17:02       1.9 km  av4 (fresh look done 2026-11-29)
    short_trajtr/2023-03-18-16-30-27      952  3.81  21-23  03-18 16:33       3.6 km  av6 (fresh, sealed 2026-12-01)
    short_trajtr/2023-03-18-16-43-16     1205  4.81  23-25  03-18 16:44       4.5 km  fresh, SEALED 2026-12-14 (Phase 4 exit test)
    short_trajtr/2023-03-18-16-55-37     1076  4.31  25-27  03-18 16:57       4.1 km  av2 (design; only part 27 used: 498 fr)
Without part 027 on disk, fetch only its last 8 MB with an HTTP range request and pass it as --cd-tail (the central
directory is ~1-2 MB at the very end). Members that straddle two parts are read across them when both are on disk
(before 2026-12-01 they were skipped: av3 lost 1 of 922 frames, av4 1 of 501). --only limits extraction to sequence
prefixes, so neighbouring sequences in shared parts are not extracted by accident.

Usage:
    python3 -I scripts/extract_aerialvl_parts.py \
        --parts-dir Datasets/AerialVL/val_zip_parts --out Datasets/AerialVL/extracted [--parts 19,20,21] \
        [--cd-tail tail.bin --cd-tail-start <byte offset of the tail inside part 027>] \
        [--only short_trajtr/2023-03-18-16-30-27,long_trajtr/2023-03-18-12-18-25]
"""
import argparse
import collections
import struct
import sys
import zlib
from pathlib import Path, PurePosixPath

PART = 2 ** 31
LAST_PART = 27


def read_central_directory(last_part: Path, tail_start: int = 0):
    """`last_part` is part 027, or (tail_start > 0) just its tail beginning at byte `tail_start` of part 027."""
    base = (LAST_PART - 1) * PART + tail_start
    d = last_part.read_bytes()
    e = d.rfind(b"PK\x06\x06")  # ZIP64 end-of-central-directory record
    if e < 0:
        sys.exit("ZIP64 EOCD not found in the last part")
    cd_size, cd_off = struct.unpack("<QQ", d[e + 40:e + 56])
    if cd_off < base:
        sys.exit("central directory starts before the fetched tail; fetch a longer tail")
    cd = d[cd_off - base: cd_off - base + cd_size]
    ents, i = [], 0
    while i < len(cd) and cd[i:i + 4] == b"PK\x01\x02":
        meth, = struct.unpack("<H", cd[i + 10:i + 12])
        crc, csz, usz = struct.unpack("<III", cd[i + 16:i + 28])
        nl, el, cl = struct.unpack("<HHH", cd[i + 28:i + 34])
        off, = struct.unpack("<I", cd[i + 42:i + 46])
        name = cd[i + 46:i + 46 + nl].decode("utf-8", errors="replace")
        ex = cd[i + 46 + nl:i + 46 + nl + el]
        j = 0
        while j + 4 <= len(ex):
            hid, hl = struct.unpack("<HH", ex[j:j + 4])
            body, k = ex[j + 4:j + 4 + hl], 0
            if hid == 1:  # ZIP64 extended info: fields present only if the 32-bit one is saturated
                if usz == 0xFFFFFFFF:
                    usz, = struct.unpack("<Q", body[k:k + 8]); k += 8
                if csz == 0xFFFFFFFF:
                    csz, = struct.unpack("<Q", body[k:k + 8]); k += 8
                if off == 0xFFFFFFFF:
                    off, = struct.unpack("<Q", body[k:k + 8]); k += 8
            j += 4 + hl
        ents.append(dict(off=off, csz=csz, usz=usz, meth=meth, crc=crc, name=name))
        i += 46 + nl + el + cl
    return ents


def read_abs(have, off: int, n: int):
    """Read n bytes at absolute archive offset `off`, continuing into the next part when needed.
    Returns None if any needed part is not on disk (or a part is shorter than a full split)."""
    out = bytearray()
    while n > 0:
        part = off // PART + 1
        if part not in have:
            return None
        with open(have[part], "rb") as f:
            f.seek(off - (part - 1) * PART)
            chunk = f.read(min(n, part * PART - off))
        if not chunk:
            return None
        out += chunk
        off += len(chunk)
        n -= len(chunk)
    return bytes(out)


def safe_relpath(name: str):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        return None
    return Path(*p.parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--parts", default=None,
                    help="comma-separated part numbers to extract from (e.g. 19,20,21); default: every part on disk. "
                         "The last part is always read for the central directory.")
    ap.add_argument("--cd-tail", type=Path, default=None,
                    help="range-fetched tail of part 027 holding the central directory (instead of the whole part)")
    ap.add_argument("--cd-tail-start", type=int, default=0, help="byte offset of --cd-tail inside part 027")
    ap.add_argument("--only", default=None,
                    help="comma-separated member-path prefixes to extract (e.g. short_trajtr/2023-03-18-16-30-27)")
    args = ap.parse_args()

    if args.cd_tail:
        ents = read_central_directory(args.cd_tail, args.cd_tail_start)
    else:
        ents = read_central_directory(args.parts_dir / f"VAL.zip.{LAST_PART:03d}")
    only = [x.strip().rstrip("/") + "/" for x in args.only.split(",")] if args.only else None
    have = {int(p.suffix[1:]): p for p in args.parts_dir.glob("VAL.zip.[0-9][0-9][0-9]")}
    if args.parts:
        want = {int(x) for x in args.parts.split(",")}
        have = {k: v for k, v in have.items() if k in want}
    print(f"{len(ents)} archive members; parts on disk: {sorted(have)}")

    done, skipped = collections.Counter(), collections.Counter()
    for e in ents:
        rel = safe_relpath(e["name"])
        if rel is None:
            print(f"  refusing unsafe member name: {e['name']!r}")
            continue
        if e["name"].endswith("/"):
            continue
        if only and not any(e["name"].startswith(o) for o in only):
            continue
        top = str(rel.parent)
        lh = read_abs(have, e["off"], 30)
        if lh is None:
            skipped[top] += 1
            continue
        if lh[:4] != b"PK\x03\x04":
            print(f"  bad local header: {e['name']}")
            continue
        nl, el = struct.unpack("<HH", lh[26:30])
        payload = read_abs(have, e["off"] + 30 + nl + el, e["csz"])
        if payload is None:
            skipped[top] += 1  # needs a part that is not on disk (incl. straddling into one)
            continue
        data = zlib.decompress(payload, -15) if e["meth"] == 8 else payload
        if len(data) != e["usz"] or (zlib.crc32(data) & 0xFFFFFFFF) != e["crc"]:
            print(f"  CRC/size mismatch, skipped: {e['name']}")
            continue
        dst = args.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        done[top] += 1

    print("extracted:")
    for k, v in sorted(done.items()):
        print(f"  {v:5d}  {k}")
    print(f"not available (part missing or straddling): {sum(skipped.values())} members")


if __name__ == "__main__":
    main()
