"""Ground-truth exclusion table: dataset label defects that are never scored.

Python twin of the C++ loadGroundTruthExclusions() (GroundTruthAnnotator); both read the tracked
data/ground_truth_exclusions.csv, the single source of truth (2026-12-01). Columns
sample,first_frame,last_frame,reason; frames are 0-based VIDEO indices (image filename number - 1), inclusive;
'#' lines are comments; the reason is the rest of the line.

Stdlib only (evaluate_ground_truth.py must run without numpy). Strict: a missing table or a malformed row raises,
because a silently ignored exclusion puts mislabelled frames back into the scores.
"""
from pathlib import Path
import re

TABLE = Path(__file__).resolve().parent.parent / "data" / "ground_truth_exclusions.csv"
HEADER = "sample,first_frame,last_frame,reason"


def load(path=TABLE):
    """{sample_name: [(first_frame, last_frame, reason), ...]}"""
    spans = {}
    header_seen = False
    with open(path, newline="") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            if not header_seen:
                if not line.startswith(HEADER):
                    raise ValueError(f"{path}: unexpected header {line!r}")
                header_seen = True
                continue
            parts = line.split(",", 3)
            if len(parts) < 3:
                raise ValueError(f"{path}:{line_no}: malformed row {line!r}")
            try:
                first, last = int(parts[1]), int(parts[2])
            except ValueError:
                raise ValueError(f"{path}:{line_no}: malformed row {line!r}") from None
            if not parts[0] or first < 0 or last < first:
                raise ValueError(f"{path}:{line_no}: invalid span {line!r}")
            spans.setdefault(parts[0], []).append((first, last, parts[3] if len(parts) > 3 else ""))
    if not header_seen:
        raise ValueError(f"{path}: no header row")
    return spans


def spans_for(sample, path=TABLE):
    """[(first_frame, last_frame, reason), ...] for one sample name (e.g. 'uavvisloc_06')."""
    return load(path).get(sample, [])


def is_excluded(frame, spans):
    return any(a <= frame <= b for a, b, _ in spans)


def sample_from_gt_path(gt_path):
    """'CSV Files/ground_truth_uavvisloc_06.csv' -> 'uavvisloc_06' (None if the name doesn't follow the pattern)."""
    m = re.fullmatch(r"ground_truth_(.+)\.csv", Path(gt_path).name)
    return m.group(1) if m else None
