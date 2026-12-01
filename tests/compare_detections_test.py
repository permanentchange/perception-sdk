import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compare_detections import bev_iou, compare, load_frames, match


def det(x=0, yaw=0, cls=1, score=0.8):
    return cls, (x, 0, 0, 2, 1, 1, yaw), score


class ComparisonTest(unittest.TestCase):
    def test_geometry(self):
        a = det()[1]
        self.assertAlmostEqual(bev_iou(a, a), 1)
        self.assertAlmostEqual(bev_iou(a, det(yaw=math.pi)[1]), 1)
        self.assertAlmostEqual(bev_iou(a, det(yaw=math.pi/2)[1]), 1/3)
        self.assertEqual(bev_iou(a, det(x=3)[1]), 0)

    def test_maximum_matching(self):
        # Greedy first choice would leave the second reference unmatched.
        self.assertEqual(match([det(0.1), det(0.0)], [det(0.0), det(0.4)], 0.5, 0.31), [(0, 1), (1, 0)])
        self.assertEqual(match([det()], [det(cls=2)], 0.5, 0.5), [])

    def test_report(self):
        a = {"a.pcd": [det(yaw=math.pi-0.001)], "b.pcd": []}
        b = {"b.pcd": [], "a.pcd": [det(yaw=-math.pi+0.001), det(x=5)]}
        r = compare(a, b, expected_frames=2)
        self.assertEqual((r["matched"], r["reference_only"], r["candidate_only"], r["different_frames"]), (1, 0, 1, 1))
        self.assertAlmostEqual(r["max_abs_box_delta"][6], 0.002)
        self.assertIsNone(compare({"a.pcd": []}, {"a.pcd": []})["min_bev_iou"])
        with self.assertRaises(ValueError):
            compare(a, {"b.pcd": []})
        with self.assertRaises(ValueError):
            compare(a, b, expected_frames=3)

    def test_load(self):
        stamp = 1788072717489226559
        name = f"{stamp}.pcd"
        sdk = {"file": name, "status": "ok", "timestamp_ns": stamp,
               "objects": [{"class_id": 1, "box": det()[1], "score": 0.8}]}
        legacy = {"file_name": name, "timestamp_ns": stamp,
                  "detections": [{"label": 1, "box": det()[1], "score": 0.8}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"frames.jsonl"
            def read(*records):
                path.write_text("".join(json.dumps(r)+"\n" for r in records))
                return load_frames(path, True)
            self.assertEqual(read(sdk), read(legacy))
            for bad in (dict(sdk, status="error"), dict(sdk, timestamp_ns=stamp+1),
                        dict(sdk, objects=[dict(sdk["objects"][0], score=float("nan"))]),
                        dict(sdk, objects=[dict(sdk["objects"][0], class_id=True)])):
                with self.assertRaises(ValueError):
                    read(bad)
            with self.assertRaises(ValueError):
                read(sdk, sdk)
            with self.assertRaises(ValueError):
                read()


if __name__ == "__main__":
    unittest.main()
