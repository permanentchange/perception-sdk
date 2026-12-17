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
from bevfusion_det_fixture import manifest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "bevfusion_det" / "prepare_bevfusion_det_xtreme1.py"


class AdapterTest(unittest.TestCase):
    def test_two_frames_and_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            for folder in ("lidar_point_cloud_0", "camera_config", *(f"camera_image_{i}" for i in range(5))):
                (data / folder).mkdir(parents=True)
            model = root / "model.yaml"
            m=manifest(deployment=True)
            m['model_spec']['camera_slots']=[f'camera_image_{i}' for i in range(5)]
            m['model_spec']['num_views']=5
            m['cameras']['slots']=m['model_spec']['camera_slots']
            from bevfusion_det.bevfusion_det_contract import expected_ports
            for name,(inputs,outputs) in expected_ports(m['model_spec']).items():
                for role,ports in [('inputs',inputs),('outputs',outputs)]:
                    for key,shape in ports.items():m['graphs'][name][role][key]['shape']=shape
            model.write_text(yaml.safe_dump(m))
            lidar2cam = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 1], [0, 0, 0, 1]], dtype=float)
            item = {"camera_internal": {"fx": 15.0, "fy": 15.0, "cx": 8.0, "cy": 8.0},
                    "width": 16, "height": 16,
                    "camera_external": lidar2cam.ravel(order="F").tolist(), "rowMajor": False}
            stamps = ["1234567", "1234568"]
            for stamp in stamps:
                (data/"camera_config"/f"{stamp}.json").write_text(json.dumps({"items": [item] * 5} if stamp == stamps[0] else [item] * 5))
                for i in range(5):
                    Image.new("RGB", (16, 16), (i, 20, 30)).save(data/f"camera_image_{i}"/f"{stamp}.jpg")
            pcd1 = b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 1\nTYPE F F F U\nCOUNT 1 1 1 1\nWIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA binary\n"
            pcd1 += (struct.pack("<fffB", 1.0, 2.0, 3.0, 125)
                     + struct.pack("<fffB", float("nan"), float("nan"), float("nan"), 0)
                     + struct.pack("<fffB", 4.0, 5.0, 6.0, 99))
            (data/"lidar_point_cloud_0"/f"{stamps[0]}.pcd").write_bytes(pcd1)
            pcd2 = b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\nnan nan nan\n8 9 10\n"
            (data/"lidar_point_cloud_0"/f"{stamps[1]}.pcd").write_bytes(pcd2)
            output = root / "test_outputs/bevfusion_det/prepared"
            cmd = [sys.executable, str(TOOL), "--data-dir", str(data),
                   "--model-config", str(model)]
            completed = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True)
            self.assertIn("skipped 1/3 non-finite XYZ points", completed.stdout)
            self.assertIn("skipped 1/2 non-finite XYZ points", completed.stdout)
            config = yaml.safe_load((output/"runtime.yaml").read_text())
            self.assertEqual(config["score_threshold"], 0.3)
            self.assertEqual(config["point_cloud_frame_id"], "lidar")
            self.assertEqual(config["T_ego_from_point_cloud"], [0, 0, 0, 1, 0, 0, 0])
            self.assertEqual(len(config["cameras"]), 5)
            self.assertEqual(yaml.safe_load((output/"jobs.yaml").read_text())[0]["id"], stamps[0])
            cal = config["cameras"][0]["native_calibration"]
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
            fail = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("Output directory exists", fail.stderr)

    def test_bad_attributes_of_valid_points_still_fail(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("bevfusion_det_xtreme1_adapter", TOOL)
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.pcd"
            prefix = "VERSION 0.7\nFIELDS x y z intensity has_intensity\nSIZE 4 4 4 1 1\nTYPE F F F U U\nCOUNT 1 1 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n"
            path.write_text(prefix + "1 2 3 nan 1\n")
            with self.assertRaisesRegex(ValueError, "non-finite intensity"):
                adapter.read_pcd(path)
            path.write_text(prefix + "1 2 3 12 2\n")
            with self.assertRaisesRegex(ValueError, "non-binary has_intensity"):
                adapter.read_pcd(path)
            path.write_text(prefix + "nan nan nan 0 1\n")
            with self.assertRaisesRegex(ValueError, "no finite XYZ points"):
                adapter.read_pcd(path)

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
