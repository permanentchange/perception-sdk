#!/usr/bin/env python3
"""CPU-only tests for Xtreme1 input adaptation."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml
from PIL import Image

TOOL = Path(__file__).resolve().parents[1] / "tools" / "prepare_bf1111_xtreme1.py"


class AdapterTest(unittest.TestCase):
    def test_two_frames_and_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            for folder in ("lidar_point_cloud_0", "camera_config", *(f"camera_image_{i}" for i in range(5))):
                (data / folder).mkdir(parents=True)
            model = root / "model.yaml"
            model.write_text("test: only\n")
            lidar2cam = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 1], [0, 0, 0, 1]], dtype=float)
            item = {"camera_internal": {"fx": 15.0, "fy": 15.0, "cx": 8.0, "cy": 8.0},
                    "width": 16, "height": 16,
                    "camera_external": lidar2cam.ravel(order="F").tolist(), "rowMajor": False}
            stamps = ["1234567", "1234568"]
            for stamp in stamps:
                (data/"camera_config"/f"{stamp}.json").write_text(json.dumps({"items": [item] * 5}))
                for i in range(5):
                    Image.new("RGB", (16, 16), (i, 20, 30)).save(data/f"camera_image_{i}"/f"{stamp}.jpg")
            pcd1 = b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 1\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n"
            pcd1 += struct.pack("<fffB", 1.0, 2.0, 3.0, 125) + struct.pack("<fffB", 4.0, 5.0, 6.0, 99)
            (data/"lidar_point_cloud_0"/f"{stamps[0]}.pcd").write_bytes(pcd1)
            pcd2 = b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n8 9 10\n"
            (data/"lidar_point_cloud_0"/f"{stamps[1]}.pcd").write_bytes(pcd2)
            output = root / "prepared"
            cmd = [sys.executable, str(TOOL), "--data-dir", str(data),
                   "--model-config", str(model), "--output-dir", str(output), "--score-threshold", "0.05"]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            config = yaml.safe_load((output/"runtime.yaml").read_text())
            self.assertEqual(config["score_threshold"], 0.05)
            self.assertEqual(len(config["model_calibrations"]), 5)
            self.assertEqual(yaml.safe_load((output/"jobs.yaml").read_text())[0]["id"], stamps[0])
            cal = config["model_calibrations"][0]
            np.testing.assert_allclose(np.array(cal["cam2lidar"]).reshape(4, 4), np.linalg.inv(lidar2cam), atol=1e-6)
            k = np.eye(4)
            k[0, 0] = k[1, 1] = 15.0
            k[0, 2] = k[1, 2] = 8.0
            np.testing.assert_allclose(np.array(cal["lidar2img"]).reshape(4, 4), k @ lidar2cam)
            xyzih1 = np.fromfile(output/"points"/f"{stamps[0]}.bin", dtype="<f4").reshape(-1, 5)
            self.assertEqual(xyzih1.tolist(), [[1., 2., 3., 125., 1.], [4., 5., 6., 99., 1.]])
            xyzih2 = np.fromfile(output/"points"/f"{stamps[1]}.bin", dtype="<f4").reshape(-1, 5)
            self.assertEqual(xyzih2.tolist(), [[8., 9., 10., 0., 0.]])
            self.assertEqual(yaml.safe_load((output/f"{stamps[0]}.frame.yaml").read_text())["timestamp_ns"], 1234567)
            fail = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("Output directory exists", fail.stderr)

    def test_invalid_score_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root/"model.yaml"
            f.write_text("x: y\n")
            cmd = [sys.executable, str(TOOL), "--data-dir", str(root),
                   "--model-config", str(f), "--output-dir", str(root/"output")]
            for invalid in ("nan", "-0.01", "1.01", "inf"):
                result = subprocess.run(cmd + ["--score-threshold", invalid], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--score-threshold must be finite", result.stderr)


if __name__ == "__main__":
    unittest.main()
