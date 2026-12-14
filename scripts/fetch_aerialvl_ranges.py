#!/usr/bin/env python3
"""
Download ONLY the byte ranges of AerialVL's VAL.zip that hold the chosen sequences (resumable).

AerialVL ships one ZIP64 archive cut into 2^31-byte parts (VAL.zip.001..027, see extract_aerialvl_parts.py).
A sequence's members are stored contiguously, so its bytes are one absolute span of the concatenated archive.
This script:
  1. range-fetches the last 8 MB of part 027 (the central directory) unless --cd-tail already exists,
  2. computes each requested sequence's absolute byte span from the central directory,
  3. downloads that span in 64 MiB chunks (never crossing a part boundary) with `curl -r`, writing each chunk
     at its offset into a SPARSE local part file VAL.zip.NNN, and logs it in range_done.txt (`part:start-end`,
     absolute offsets) so a rerun skips finished chunks.
Then extract with:
    python3 -I scripts/extract_aerialvl_parts.py --parts-dir <dir> --out Datasets/AerialVL/extracted \
        --cd-tail <dir>/cd_tail_027.bin --cd-tail-start <printed> --only <seq>
(the extractor CRC-checks every member, so a corrupt chunk shows up as a CRC mismatch, not as silent bad data).

Usage:
    python3 -I scripts/fetch_aerialvl_ranges.py --parts-dir Datasets/AerialVL/val_zip_parts \
        --only short_trajtr/2023-03-18-16-43-16,long_trajtr/2023-03-18-12-47-05 [--dry-run]
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

URL = "https://huggingface.co/datasets/hmf21/AerialVL/resolve/main/images/VAL/VAL.zip.{:03d}"
PART = 2 ** 31
LAST_PART = 27
LAST_PART_SIZE = 1936258019          # Content-Length of VAL.zip.027 (checked 2026-12-14)
TAIL = 8 * 2 ** 20
CHUNK = 64 * 2 ** 20
SLACK = 2 ** 20                      # covers the last member's local header name/extra fields


def load_extractor():
    p = Path(__file__).with_name("extract_aerialvl_parts.py")
    spec = importlib.util.spec_from_file_location("extract_aerialvl_parts", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def curl_range(url: str, start: int, end: int, out: Path):
    """Inclusive byte range [start, end] of one part -> out. Raises on HTTP error or short read."""
    subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-delay", "5", "--retry-all-errors",
                    "-r", f"{start}-{end}", "-o", str(out), url], check=True)
    if out.stat().st_size != end - start + 1:
        raise RuntimeError(f"short read {out.stat().st_size} != {end - start + 1}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts-dir", required=True, type=Path)
    ap.add_argument("--only", required=True, help="comma-separated sequence prefixes")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.parts_dir.mkdir(parents=True, exist_ok=True)
    ex = load_extractor()

    tail = a.parts_dir / "cd_tail_027.bin"
    tail_start = LAST_PART_SIZE - TAIL
    if not tail.exists():
        curl_range(URL.format(LAST_PART), tail_start, LAST_PART_SIZE - 1, tail)
    ents = ex.read_central_directory(tail, tail_start)

    spans = []
    for seq in [s.strip().rstrip("/") + "/" for s in a.only.split(",")]:
        es = [e for e in ents if e["name"].startswith(seq) and not e["name"].endswith("/")]
        if not es:
            sys.exit(f"no members for {seq}")
        lo = min(e["off"] for e in es)
        hi = max(e["off"] + 30 + len(e["name"].encode()) + e["csz"] for e in es) + SLACK
        spans.append((lo, hi))
        print(f"{seq}: {len(es)} members, bytes {lo}-{hi} ({(hi - lo) / 1e9:.2f} GB), "
              f"parts {lo // PART + 1}-{hi // PART + 1}")
    print(f"total {sum(h - l for l, h in spans) / 1e9:.2f} GB; --cd-tail-start {tail_start} for the extractor")

    log = a.parts_dir / "range_done.txt"
    done = set(log.read_text().split()) if log.exists() else set()
    todo = []
    for lo, hi in spans:
        off = lo
        while off < hi:
            part = off // PART + 1
            end = min(off + CHUNK, hi, part * PART)       # exclusive; never cross a part boundary
            todo.append((part, off, end))
            off = end
    todo = [t for t in todo if f"{t[0]}:{t[1]}-{t[2]}" not in done]
    print(f"{len(todo)} chunks to fetch")
    if a.dry_run:
        return

    for i, (part, s, e) in enumerate(todo, 1):
        base = (part - 1) * PART
        with tempfile.NamedTemporaryFile(dir=a.parts_dir, delete=False) as t:
            tmp = Path(t.name)
        try:
            curl_range(URL.format(part), s - base, e - base - 1, tmp)
            dst = a.parts_dir / f"VAL.zip.{part:03d}"
            with open(dst, "r+b" if dst.exists() else "wb") as f:      # sparse: seek past the hole and write
                f.seek(s - base)
                f.write(tmp.read_bytes())
                f.flush()
                os.fsync(f.fileno())
        finally:
            tmp.unlink(missing_ok=True)
        with open(log, "a") as f:
            f.write(f"{part}:{s}-{e}\n")
        print(f"[{i}/{len(todo)}] part {part:03d} {s}-{e}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
