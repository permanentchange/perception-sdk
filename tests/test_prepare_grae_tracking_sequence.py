"""Scene membership/time provenance must survive preparation without invented poses."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_tracking", ROOT / "tools/prepare_grae_tracking_sequence.py")
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


class SequencePreparationTest(unittest.TestCase):
    def fixture(self, root):
        metadata = root / "meta"
        metadata.mkdir()
        points = root / "samples/lidar_point_cloud_0"
        points.mkdir(parents=True)
        stamps = [1700000000123456789, 1700000000123456790]
        for stamp in stamps:
            (points / f"{stamp}.pcd").write_text("test fixture, never inferred")
        scene = {"token": "s", "name": "drive", "first_sample_token": "a", "last_sample_token": "b", "nbr_samples": 2}
        samples = [{"token": "a", "scene_token": "s", "timestamp": stamps[0], "prev": "", "next": "b"},
                   {"token": "b", "scene_token": "s", "timestamp": stamps[1], "prev": "a", "next": ""}]
        sensor = [{"token": str(i), "sample_token": token, "channel": "lidar_point_cloud_0",
                   "filename": f"samples/lidar_point_cloud_0/{stamp}.bin", "timestamp": stamp}
                  for i, (token, stamp) in enumerate(zip(("a", "b"), stamps))]
        for name, data in (("scene", [scene]), ("sample", samples), ("sample_data", sensor)):
            (metadata / f"{name}.json").write_text(json.dumps(data))
        return metadata, samples, stamps

    def test_exact_ns_link_order_and_no_fabricated_pose(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            metadata, _, stamps = self.fixture(root)
            frames = TOOL.scene_frames(root, metadata, "drive", 0, 2)
            self.assertEqual([f["timestamp_ns"] for f in frames], stamps)
            self.assertFalse(any("ego_pose" in f for f in frames))
            self.assertEqual([f["timestamp_ns"] for f in TOOL.scene_frames(root, metadata, "drive", 1, 1)], stamps[1:])
            config = root / "config.yaml"
            config.write_text("test: config\n")
            output = root / "out"
            TOOL.main(["--backend", "centerpoint", "--dataset-root", str(root), "--metadata-dir", str(metadata),
                       "--scene", "drive", "--count", "2", "--timestamps-are-ns", "--detector-config", str(config),
                       "--tracker-config", str(config), "--output-dir", str(output)])
            manifest = json.loads((output / "sequences.yaml").read_text())
            self.assertEqual(manifest["sequences"][0]["frames"], frames)
            self.assertEqual(json.loads((output / "smoke.json").read_text())["options"], ["--static-ego", "--assume-ego"])

    def test_bad_chain_cross_scene_time_and_capacity_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            metadata, samples, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "range"):
                TOOL.scene_frames(root, metadata, "drive", 0, 3)
            for key, value in (("scene_token", "other"), ("prev", "wrong"), ("timestamp", samples[0]["timestamp"]), ("next", "a")):
                bad = [dict(x) for x in samples]
                bad[1][key] = value
                (metadata / "sample.json").write_text(json.dumps(bad))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    TOOL.scene_frames(root, metadata, "drive", 0, 2)


if __name__ == "__main__":
    unittest.main()
