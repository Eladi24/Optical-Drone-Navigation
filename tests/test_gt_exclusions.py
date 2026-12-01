"""Python side of the ground-truth exclusion table (twin of tests/test_gt_exclusions.cpp). Stdlib only, so it runs in CI.

Regression for a silent scoring split (2026-12-01): flight 06's frames 92-183 carry GPS labels 6 stills behind the
images. stills_odometry_fusion excluded them, but evaluate_ground_truth.py (and run_benchmark / review_flight, which
pool its rows) still scored them. All read data/ground_truth_exclusions.csv now.
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import evaluate_ground_truth as egt  # noqa: E402
import gt_exclusions  # noqa: E402

TEL_HEADER = ["Frame", "Time_Sec", "Raw_Lat", "Raw_Lng", "Filtered_Lat", "Filtered_Lng", "Match_Confidence"]


class TrackedTable(unittest.TestCase):
    def test_holds_flight_06(self):
        self.assertEqual([(a, b) for a, b, _ in gt_exclusions.spans_for("uavvisloc_06")], [(92, 183)])

    def test_sample_from_gt_path(self):
        self.assertEqual(gt_exclusions.sample_from_gt_path("CSV Files/ground_truth_uavvisloc_06.csv"), "uavvisloc_06")
        self.assertIsNone(gt_exclusions.sample_from_gt_path("other.csv"))

    def test_fusion_uses_the_table(self):
        try:
            import numpy  # noqa: F401  (stills_odometry_fusion needs numpy; CI may not have it)
        except ImportError:
            self.skipTest("numpy not available")
        import stills_odometry_fusion as sof
        self.assertEqual(sof.GT_EXCLUDE.get("06"), [(92, 183)])


class Strictness(unittest.TestCase):
    def _load(self, text):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(text)
        return gt_exclusions.load(f.name)

    def test_malformed_and_reversed_raise(self):
        hdr = "sample,first_frame,last_frame,reason\n"
        for bad in (hdr + "uavvisloc_06,92,abc,x\n", hdr + "uavvisloc_06,183,92,x\n", "uavvisloc_06,92,183,x\n"):
            with self.assertRaises(ValueError):
                self._load(bad)

    def test_reason_may_contain_commas(self):
        spans = self._load("# c\nsample,first_frame,last_frame,reason\nuavvisloc_06,1,2,a, b\n")
        self.assertEqual(spans, {"uavvisloc_06": [(1, 2, "a, b")]})


class ComputeStats(unittest.TestCase):
    """End to end: a flight-06 GT file scores only the frames outside 92-183."""

    def test_excluded_frames_not_scored(self):
        with tempfile.TemporaryDirectory() as d:
            gt_path = Path(d) / "ground_truth_uavvisloc_06.csv"
            tel_path = Path(d) / "telemetry.csv"
            with open(gt_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Frame", "Time_Sec", "Lat", "Lng", "Label"])
                for k in range(200):
                    w.writerow([k, 3 * k, 30.0, 120.0, f"06_{k + 1:04d}.JPG"])
            with open(tel_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(TEL_HEADER)
                for k in range(200):
                    # 1 km off inside the defect span, exact elsewhere.
                    lat = 30.0 + (1000.0 / 111320.0 if 92 <= k <= 183 else 0.0)
                    w.writerow([k, 3 * k, lat, 120.0, lat, 120.0, 0.9])
            r = egt.compute_stats(str(gt_path), str(tel_path))
            self.assertEqual(r["excluded_gt"], 92)
            self.assertEqual(r["n"], 108)
            self.assertAlmostEqual(r["filt"]["mean"], 0.0, places=6)
            # The same data under another sample name is scored in full.
            r_other = egt.compute_stats(str(gt_path), str(tel_path), sample="uavvisloc_03")
            self.assertEqual(r_other["n"], 200)
            self.assertGreater(r_other["filt"]["mean"], 400.0)


if __name__ == "__main__":
    unittest.main()
