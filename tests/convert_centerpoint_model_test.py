import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
from centerpoint_voxel.deploy import UniqueLoader, build_package, convert

# v8.0 configuration from the real smoke-test export, without model binaries.
SOURCE = yaml.safe_load('''
version: v8.0
file_list: [centerpoint.scn.onnx, rpn_centerhead.engine, model.yaml]
model:
  runtime_backend: centerpoint_voxel
  scn_onnx_path: centerpoint.scn.onnx
  head_engine_path: rpn_centerhead.engine
  decode_mode: centerpoint_mmdeploy
  yaw_encoding: sin_cos
  num_point_features: 5
  point_cloud_range: [-8.0, -8.0, -1.0, 16.0, 8.0, 3.0]
  post_center_range: [-10.0, -10.0, -1.0, 18.0, 10.0, 3.0]
  voxel_size: [0.05, 0.05, 0.1]
  sparse_shape: [41, 320, 480]
  out_size_factor: 8
  bbox_code_size: 9
  norm_bbox: true
  has_velocity: true
  label_names: [vehicle.electric_two_wheeler.unridden, human.pedestrian, vehicle.electric_two_wheeler.ridden, vehicle.bicycle.unridden, vehicle.general, vehicle.sightseeing, vehicle.bicycle.ridden, vehicle.tricycle.unridden, vehicle.tricycle.ridden]
  task_num_classes: [2, 1, 2, 1, 1, 2]
  task_label_ids: [[0, 2], [1], [3, 6], [4], [5], [7, 8]]
runtime:
  max_points_per_voxel: 16
  min_voxels: 100
  max_voxels: 100000
  max_points: 300000
  frame_num: 1
  bbox_max_num: 500
  score_threshold: 0.1
postprocess:
  self_car_box: [0.7, 0, 0, 1.8, 1.4, 0.2, 0]
  self_car_nms_thresh: 0.01
  nms_thresh: 0.2
  nms_pre_maxsize: 1000
  nms_post_maxsize: 83
  final_score_threshold: 0.3
  label_score_thresh: [0.52, 0.63, 0.55, 0.60, 0.50, 0.10, 0.47, 0.40, 0.60]
  nms_type: iou_min_bev
  nms_label_groups: [{labels: [0, 1, 2, 3, 4, 5, 6, 7, 8], nms_thresh: 0.3, nms_pre_maxsize: 500, nms_post_maxsize: 50}]
  label_mapping: [0, 1, 0, 0, 3, 4, 0, 2, 2]
  mapped_label_names: [bi, ped, tri, car, sight]
''')


class ConvertTest(unittest.TestCase):
    def test_verified_manifest(self):
        expected = yaml.safe_load((ROOT/"models/centerpoint_voxel/config.example.yaml").read_text())
        expected["schema_version"] = 1
        expected["runtime"].pop("device_id")
        expected["runtime"].pop("ego_frame_id")
        self.assertEqual(convert(SOURCE, [0, 0, 0, 0]), expected)

    def test_source_values_not_template(self):
        source = copy.deepcopy(SOURCE)
        source["runtime"]["bbox_max_num"] = 300
        source["postprocess"]["label_score_thresh"][1] = 0.7
        source["postprocess"]["nms_label_groups"][0]["nms_thresh"] = 0.4
        result = convert(source, [1, 2, 3, 0.1])
        self.assertEqual(result["runtime"]["topk"], 300)
        self.assertEqual(result["postprocess"]["class_thresholds"][1], 0.7)
        self.assertEqual(result["postprocess"]["groups"][0]["threshold"], 0.4)
        self.assertEqual(result["model"]["model_to_ego"], [1, 2, 3, 0.1])

    def test_reject_unsupported_or_invalid(self):
        for section, key, bad in (("model", "decode_mode", "other"), ("model", "num_point_features", 4),
                                  ("runtime", "frame_num", 2), ("model", "sparse_shape", [1, 320, 480]),
                                  ("runtime", "max_voxels", 300001), ("model", "task_label_ids", [[0, 0]]),
                                  ("postprocess", "label_score_thresh", [float("nan")]*9),
                                  ("model", "scn_onnx_path", "../other.onnx"), ("model", "new_key", 1)):
            with self.subTest(key=key):
                source = copy.deepcopy(SOURCE)
                source[section][key] = bad
                with self.assertRaises(ValueError):
                    convert(source, [0, 0, 0, 0])
        with self.assertRaises(ValueError):
            yaml.load("version: v8.0\nversion: v8.0\n", Loader=UniqueLoader)
        with self.assertRaises(ValueError):
            convert(dict(SOURCE, version="v7.0"), [0, 0, 0, 0])

    def test_package_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"source"
            source.mkdir()
            original = {"model.yaml": yaml.safe_dump(SOURCE).encode(), "centerpoint.scn.onnx": b"SCN fixture",
                        "rpn_centerhead.onnx": b"Head fixture", "rpn_centerhead.engine": b"stale engine",
                        "end2end.engine": b"unused", "end2end.onnx": b"unused"}
            for name, data in original.items():
                (source/name).write_bytes(data)
            # Test the process/packaging contract without pretending to build a real Engine.
            trtexec = root/"fake-trtexec"
            trtexec.write_text("#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\n"
                               "assert '--fp16' in sys.argv and '--device=0' in sys.argv\n"
                               "assert '--inputIOFormats=fp16:chw' in sys.argv and '--outputIOFormats=fp32:chw' in sys.argv\n"
                               "Path(next(x.split('=',1)[1] for x in sys.argv if x.startswith('--saveEngine='))).write_bytes(b'new engine fixture')\n")
            trtexec.chmod(0o755)
            out = root/"sdk-model"
            build_package(source, out, [0, 0, 0, 0], config={"schema_version": 2, "kind": "centerpoint_voxel", "runtime": {"device_id": 0, "ego_frame_id": "ego"}}, trtexec=str(trtexec))
            self.assertEqual(set(p.name for p in (out/"assets").iterdir()), {"centerpoint.scn.onnx", "rpn_centerhead.onnx", "rpn_centerhead.engine"})
            self.assertEqual((out/"assets/rpn_centerhead.engine").read_bytes(), b"new engine fixture")
            self.assertEqual(yaml.safe_load((out/"config.yaml").read_text())["kind"], "centerpoint_voxel")
            self.assertFalse((out/"model.yaml").exists())
            self.assertFalse((out/"deployment.yaml").exists())
            for line in (out/"SHA256SUMS").read_text().splitlines():
                digest, name = line.split("  ", 1)
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(), digest)
            self.assertEqual({p.name: p.read_bytes() for p in source.iterdir()}, original)
            with self.assertRaises(ValueError):
                build_package(source, out, [0, 0, 0, 0], config={"schema_version": 2, "kind": "centerpoint_voxel", "runtime": {"device_id": 0, "ego_frame_id": "ego"}}, trtexec=str(trtexec))
            with self.assertRaises(ValueError):
                build_package(source, source/"new", [0, 0, 0, 0], config={"schema_version": 2, "kind": "centerpoint_voxel", "runtime": {"device_id": 0, "ego_frame_id": "ego"}}, trtexec=str(trtexec))
            trtexec.write_text("#!/bin/sh\nexit 1\n")
            with self.assertRaises(ValueError):
                build_package(source, root/"failed", [0, 0, 0, 0], config={"schema_version": 2, "kind": "centerpoint_voxel", "runtime": {"device_id": 0, "ego_frame_id": "ego"}}, trtexec=str(trtexec))
            self.assertFalse((root/"failed").exists())
            trtexec.write_text("#!/bin/sh\nexit 0\n")
            with self.assertRaises(ValueError):
                build_package(source, root/"empty-engine", [0, 0, 0, 0], config={"schema_version": 2, "kind": "centerpoint_voxel", "runtime": {"device_id": 0, "ego_frame_id": "ego"}}, trtexec=str(trtexec))
            self.assertFalse((root/"empty-engine").exists())
            self.assertFalse(list(root.glob(".centerpoint-convert-*")))
            (source/"rpn_centerhead.onnx").unlink()
            with self.assertRaises(ValueError):
                build_package(source, root/"missing", [0, 0, 0, 0], config={"schema_version": 2, "kind": "centerpoint_voxel", "runtime": {"device_id": 0, "ego_frame_id": "ego"}}, trtexec=str(trtexec))
            self.assertFalse((root/"missing").exists())


if __name__ == "__main__":
    unittest.main()
