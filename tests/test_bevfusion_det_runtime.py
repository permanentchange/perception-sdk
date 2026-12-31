"""Frame configuration migration and geometry contracts, without model execution."""
import copy
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import yaml

from bevfusion_det_fixture import model_spec, manifest
from bevfusion_det.bevfusion_det_contract import read_yaml, validate_runtime_frames
from bevfusion_det.migrate import migrate, migrate_frames
from bevfusion_det.visualize import draw_bev
from bevfusion_det.visualize import transform_points


TOOL = Path(__file__).resolve().parents[1] / "tools/migrate_config.py"


def runtime():
    return dict(model_config="model.yaml", point_cloud_frame_id="sensor_points", ego_frame_id="vehicle",
                T_ego_from_point_cloud=[2, 1, .5, math.sqrt(.5), 0, 0, math.sqrt(.5)],
                cameras=[dict(id="front", T_ego_from_camera=[0, 0, 0, 1, 0, 0, 0],
                              source=dict(model="pinhole", width=16, height=9, intrinsic=[10, 10, 8, 4]),
                              preprocessing=dict(resize=dict(width=12, height=8, interpolation="bilinear"),
                                                 normalize=dict(mean=[1, 2, 3], std=[2, 4, 8])))])


def legacy_frames(config):
    config = copy.deepcopy(config)
    config["model_frame_id"] = config.pop("point_cloud_frame_id")
    config["T_ego_from_lidar"] = config.pop("T_ego_from_point_cloud")
    return config


class RuntimeTest(unittest.TestCase):
    def test_rename_preserves_coordinates_and_current_preprocessing(self):
        expected = runtime()
        expected["disabled_camera_ids"] = ["off"]
        expected["cameras"].append(dict(id="off"))
        original = legacy_frames(expected)
        before = copy.deepcopy(original)
        converted = migrate(original, None)
        self.assertEqual(converted, expected)
        self.assertEqual(original, before)
        self.assertEqual(migrate(converted, None), expected)

    def test_legacy_camera_and_frame_migration_together(self):
        original = legacy_frames(runtime())
        original.pop("cameras")
        matrix = np.eye(4).ravel().tolist()
        original["model_calibrations"] = [dict(id="front", width=16, height=9,
                                                cam2img=matrix, cam2lidar=matrix, lidar2img=matrix)]
        converted = migrate(original, model_spec())
        self.assertEqual(converted["point_cloud_frame_id"], "sensor_points")
        self.assertEqual(converted["T_ego_from_point_cloud"], original["T_ego_from_lidar"])
        self.assertEqual(converted["runtime"]["cameras"][0]["native_calibration"]["cam2lidar"], matrix)
        self.assertIn("preprocessing", converted["runtime"]["cameras"][0])
        self.assertNotIn("model_calibrations", converted)

    def test_invalid_and_mixed_frame_fields(self):
        for old, new in (("model_frame_id", "point_cloud_frame_id"),
                         ("T_ego_from_lidar", "T_ego_from_point_cloud")):
            mixed = runtime()
            mixed[old] = mixed[new]
            with self.subTest(field=old):
                with self.assertRaisesRegex(ValueError, "migrate explicitly"):
                    validate_runtime_frames(mixed)
                with self.assertRaisesRegex(ValueError, "mix"):
                    migrate_frames(mixed)
        for missing in ("point_cloud_frame_id", "ego_frame_id", "T_ego_from_point_cloud"):
            bad = runtime()
            bad.pop(missing)
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                migrate_frames(bad)
        partial = legacy_frames(runtime())
        partial.pop("model_frame_id")
        with self.assertRaisesRegex(ValueError, "both legacy"):
            migrate_frames(partial)
        for pose in ([0, 0, 0, 1, 0, 0], [float("nan"), 0, 0, 1, 0, 0, 0],
                     [0, 0, 0, 2, 0, 0, 0], [0, 0, 0, math.sqrt(.5), math.sqrt(.5), 0, 0]):
            bad = runtime()
            bad["T_ego_from_point_cloud"] = pose
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                validate_runtime_frames(bad)
        same = runtime()
        same.update(point_cloud_frame_id="vehicle", T_ego_from_point_cloud=[0, 0, 0, -1, 0, 0, 0])
        validate_runtime_frames(same)

    def test_cli_inline_model_and_current_cameras_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "old.yaml"
            original = legacy_frames(runtime())
            original["diagnostic_directory"] = "dump"
            source.write_text(yaml.safe_dump(original))
            (root / "model.yaml").write_text(yaml.safe_dump(manifest(deployment=True)))
            before = source.read_bytes()
            output = root / "current.yaml"
            command = [sys.executable, "-B", str(TOOL), "--kind", "bevfusion_det", "--config", str(source), "--output", str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            converted = read_yaml(output)
            self.assertEqual(converted["runtime"]["cameras"], original["cameras"])
            self.assertEqual(converted["model"]["graphs"]["camera"]["file"], str(root / "camera.engine"))
            self.assertEqual(converted["runtime"]["diagnostic_directory"], str(root / "dump"))
            saved = output.read_bytes()
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), saved)
            self.assertEqual(source.read_bytes(), before)
            source.write_text(source.read_text() + "ego_frame_id: other\n")
            output = root / "invalid.yaml"
            command[-1] = str(output)
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Duplicate", result.stderr)
            self.assertFalse(output.exists())

    def test_visualization_transforms_points_and_preserves_ego_boxes(self):
        pose = runtime()["T_ego_from_point_cloud"]
        points = np.array([[1., 0., 0.]])
        np.testing.assert_allclose(transform_points(points, pose), [[2, 2, .5]], atol=1e-6)
        np.testing.assert_array_equal(points, [[1, 0, 0]])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.array([[1, 0, 0, 0, 0]], dtype="<f4").tofile(root / "points.bin")
            detections = [dict(class_id=0, score=.8, box=[2, 2, .5, 2, 1, 1, math.pi/2])]
            draw_bev(root / "points.bin", detections, {0: "vehicle.general"}, pose, 20, "test", root / "bev.png")
            with Image.open(root / "bev.png") as image:
                self.assertGreater(image.width, 0)
                self.assertTrue((root / "bev.png").is_file())


if __name__ == "__main__":
    unittest.main()
