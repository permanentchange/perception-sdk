"""Recording preparation preserves declared point coordinates and runtime geometry."""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import yaml

from bevfusion_det_fixture import manifest
from bevfusion_det.prepare_bevfusion_det_nus import prepare


class RecordingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "recording"
        self.data.mkdir()
        self.stamp = 1797318201299945013
        sensors, records, calibrations = [], [], []
        for channel in ("LIDAR", "CAM_LEFT", "CAM_RIGHT"):
            directory = self.data / "samples" / channel
            directory.mkdir(parents=True)
            sensor = "sensor-" + channel
            sensors.append(dict(token=sensor, channel=channel))
            suffix = ".pcd" if channel == "LIDAR" else ".png"
            path = directory / ("frame" + suffix)
            if channel == "LIDAR":
                path.write_text("VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                                "WIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA ascii\n"
                                "1 2 3\nnan nan nan\n100 200 300\n")
            else:
                Image.new("RGB", (16, 9), (10, 20, 30)).save(path)
                calibrations.append(dict(token="cal-"+channel, sensor_token=sensor))
            record = dict(token="record-"+channel, sample_token="sample", sensor_token=sensor,
                          timestamp_ns=str(self.stamp), valid=True,
                          filename=str(path.relative_to(self.data)))
            if channel != "LIDAR":
                record["calibrated_sensor_token"] = "cal-" + channel
            records.append(record)
        for name, rows in dict(sample=[dict(token="sample", frame_index=0, recording_token="recording")],
                               sample_data=records, sensor=sensors, calibrated_sensor=calibrations).items():
            (self.data / (name+".json")).write_text(json.dumps(rows))
        self.model = self.root / "model.yaml"
        self.model.write_text(yaml.safe_dump(manifest(deployment=True)))
        self.slot_map = self.root / "slots.yaml"
        self.slot_map.write_text("left: CAM_LEFT\nright: CAM_RIGHT\n")
        self.runtime = dict(model_config="model.yaml", point_cloud_frame_id="sensor_points", ego_frame_id="vehicle",
                            T_ego_from_point_cloud=[2, 1, .5, math.sqrt(.5), 0, 0, math.sqrt(.5)],
                            max_time_delta_ns=0, cameras=[])
        for slot in ("left", "right"):
            self.runtime["cameras"].append(dict(id=slot, T_ego_from_camera=[0, 0, 0, 1, 0, 0, 0],
                source=dict(model="pinhole", width=16, height=9, intrinsic=[10, 10, 8, 4]),
                preprocessing=dict(resize=dict(width=12, height=8, interpolation="bilinear"),
                                   normalize=dict(mean=[1, 2, 3], std=[2, 4, 8]))))

    def convert(self, name):
        runtime_path = self.root / "runtime.yaml"
        runtime_path.write_text(yaml.safe_dump(self.runtime))
        output = self.root / "outputs" / name
        args = argparse.Namespace(dataset_root=self.data, runtime=runtime_path, output_dir=output,
            model_config=self.model, slot_map=self.slot_map, sensor_map=None, start=0, count=None,
            expected_frames=1, device=None, score_threshold=None)
        with contextlib.redirect_stdout(io.StringIO()):
            prepare(args)
        return output

    def test_independent_frame_and_pose_do_not_transform_or_filter_xyz(self):
        output = self.convert("independent")
        points = np.fromfile(output / "points/000000.bin", dtype="<f4").reshape(-1, 5)
        np.testing.assert_array_equal(points, [[1, 2, 3, 0, 0], [100, 200, 300, 0, 0]])
        runtime = yaml.safe_load((output / "runtime.yaml").read_text())
        for key in ("point_cloud_frame_id", "ego_frame_id", "T_ego_from_point_cloud", "cameras"):
            self.assertEqual(runtime[key], self.runtime[key])
        frame = yaml.safe_load((output / "000000.frame.yaml").read_text())
        self.assertEqual(frame["timestamp_ns"], self.stamp)
        self.assertEqual(frame["lidar_timestamp_ns"], self.stamp)
        self.assertTrue(all(image["timestamp_ns"] == self.stamp for image in frame["images"]))

    def test_custom_shared_ego_name(self):
        self.runtime.update(point_cloud_frame_id="vehicle", T_ego_from_point_cloud=[0, 0, 0, 1, 0, 0, 0])
        output = self.convert("same")
        runtime = yaml.safe_load((output / "runtime.yaml").read_text())
        self.assertEqual(runtime["point_cloud_frame_id"], "vehicle")

    def test_invalid_pose_or_old_fields_fail_before_output_creation(self):
        original = self.runtime["T_ego_from_point_cloud"]
        for index, pose in enumerate(([0, 0, 0, 2, 0, 0, 0],
                                      [0, 0, 0, math.sqrt(.5), math.sqrt(.5), 0, 0],
                                      [float("inf"), 0, 0, 1, 0, 0, 0])):
            self.runtime["T_ego_from_point_cloud"] = pose
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                self.convert("bad-"+str(index))
        self.runtime["T_ego_from_point_cloud"] = original
        self.runtime["model_frame_id"] = "sensor_points"
        with self.assertRaisesRegex(ValueError, "migrate explicitly"):
            self.convert("legacy")
        self.assertFalse((self.root / "outputs").exists())

    def test_late_failure_cleans_unpublished_output(self):
        (self.data / "samples/CAM_RIGHT/frame.png").unlink()
        with self.assertRaises(ValueError):
            self.convert("missing-camera")
        self.assertEqual(list((self.root / "outputs").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
