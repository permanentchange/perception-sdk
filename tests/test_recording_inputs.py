"""Raw Recording metadata contracts; no SDK execution."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import yaml

from bevfusion_det_fixture import manifest
from bevfusion_det.recording import recording_inputs, write_jobs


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
        self.runtime = dict(point_cloud_frame_id="sensor_points", ego_frame_id="vehicle",
                            T_ego_from_point_cloud=[2, 1, .5, math.sqrt(.5), 0, 0, math.sqrt(.5)],
                            max_time_delta_ns=0, cameras=[])
        for slot in ("left", "right"):
            self.runtime["cameras"].append(dict(id=slot, T_ego_from_camera=[0, 0, 0, 1, 0, 0, 0],
                source=dict(model="pinhole", width=16, height=9, intrinsic=[10, 10, 8, 4]),
                preprocessing=dict(resize=dict(width=12, height=8, interpolation="bilinear"),
                                   normalize=dict(mean=[1, 2, 3], std=[2, 4, 8]))))

    def index(self):
        model = yaml.safe_load(self.model.read_text());model.pop("kind")
        return recording_inputs(self.data, dict(schema_version=2, kind="bevfusion_det", model=model,
            runtime=self.runtime, tools={"recording": {"slot_map": yaml.safe_load(self.slot_map.read_text())}}))

    def test_raw_paths_and_independent_frames_preserve_runtime(self):
        runtime, frames = self.index()
        for key in ("point_cloud_frame_id", "ego_frame_id", "T_ego_from_point_cloud", "cameras"):
            self.assertEqual(runtime[key], self.runtime[key])
        self.assertEqual(frames[0]["timestamp_ns"], self.stamp)
        self.assertEqual(frames[0]["lidar_timestamp_ns"], self.stamp)
        self.assertEqual(frames[0]["points"], str(self.data / "samples/LIDAR/frame.pcd"))
        self.assertTrue(all(row["timestamp_ns"] == self.stamp for row in frames[0]["images"]))
        self.assertFalse(list(self.data.rglob("*.bin")))
        output = self.root / "run"
        output.mkdir()
        write_jobs(output, frames)
        descriptor = yaml.safe_load((output / "frames/000000.frame.yaml").read_text())
        self.assertEqual(descriptor["points"], frames[0]["points"])
        self.assertTrue(all(Path(row["file"]).is_absolute() for row in descriptor["images"]))
        self.assertFalse(list(output.rglob("*.pcd")))
        self.assertFalse(any(path.is_symlink() for path in output.rglob("*")))

    def test_invalid_pose_and_old_fields_fail(self):
        original = self.runtime["T_ego_from_point_cloud"]
        for pose in ([0, 0, 0, 2, 0, 0, 0], [0, 0, 0, math.sqrt(.5), math.sqrt(.5), 0, 0],
                     [float("inf"), 0, 0, 1, 0, 0, 0]):
            self.runtime["T_ego_from_point_cloud"] = pose
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                self.index()
        self.runtime["T_ego_from_point_cloud"] = original
        self.runtime["model_frame_id"] = "sensor_points"
        with self.assertRaisesRegex(ValueError, "migrate explicitly"):
            self.index()

    def test_missing_camera_and_timestamp_mismatch_fail(self):
        metadata = self.data / "sample_data.json"
        rows = json.loads(metadata.read_text())
        rows[-1]["timestamp_ns"] = str(self.stamp + 1)
        metadata.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "timestamp out of tolerance"):
            self.index()
        (self.data / "samples/CAM_RIGHT/frame.png").unlink()
        with self.assertRaises(ValueError):
            self.index()

    def test_detection_needs_no_pose_and_defaults_to_one_ordered_pass(self):
        from recording_data import lidar_frames, select_detection_frames
        from types import SimpleNamespace
        indexed = lidar_frames(self.data)
        self.assertEqual(indexed[0]["timestamp_ns"], self.stamp)
        args = SimpleNamespace(mode=None, iterations=None, nus_root=self.data)
        self.assertEqual(select_detection_frames(args, indexed), indexed)
        self.assertEqual((args.mode, args.iterations), ("sequence", 1))
        args.iterations = 2
        with self.assertRaises(ValueError):
            select_detection_frames(args, indexed)

    def test_nanosecond_order_prefix_and_duplicate_timestamps(self):
        from recording_data import lidar_frames, select_detection_frames
        from types import SimpleNamespace
        metadata = self.data / "sample_data.json"
        original = json.loads(metadata.read_text())[0]
        rows = []
        for index in (2, 0, 1):
            points = self.data / f"samples/LIDAR/{index}.pcd"
            points.write_text("metadata fixture; never inferred")
            rows.append({**original, "token": str(index), "sample_token": str(index),
                         "filename": str(points.relative_to(self.data)),
                         "timestamp_ns": str(self.stamp + index)})
        metadata.write_text(json.dumps(rows))
        frames = lidar_frames(self.data)
        self.assertEqual([row["timestamp_ns"] for row in frames], [self.stamp + i for i in range(3)])
        args = SimpleNamespace(mode=None, iterations=2, nus_root=self.data)
        self.assertEqual([row["timestamp_ns"] for row in select_detection_frames(args, frames)],
                         [self.stamp, self.stamp + 1])
        rows[0]["timestamp_ns"] = rows[1]["timestamp_ns"]
        metadata.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "distinct capture timestamps"):
            lidar_frames(self.data)


if __name__ == "__main__":
    unittest.main()
