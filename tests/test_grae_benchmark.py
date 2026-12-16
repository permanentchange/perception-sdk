"""GRAE benchmark replay and report contracts; no model inference on CPU CI."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from grae_3dmot import benchmark_grae_3dmot as bench
import yaml

CLASSES = [{"id": -1, "name": "car"}, {"id": 9, "name": "barrier"}]
CONFIG = {"object_classes": CLASSES, "ego_frame_id": "ego", "model_config": "model.yaml"}


def frame(i, sequence="s"):
    time = 1700000000000000000 + i * 100000000
    return {"record_type": "frame", "sequence": sequence, "id": str(i),
            "timestamp_ns": time, "sequence_id": i, "frame_id": "ego",
            "ego_pose": {"reference_frame_id": "reference", "timestamp_ns": time,
                         "translation": [0, 0, 0], "rotation": [1, 0, 0, 0]},
            "detections": [{"class_id": -1, "score": .9, "box": [0, 0, 1, 4, 2, 1.5, 0],
                            "velocity": None}]}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def measurement(i, n, m, ms):
    stages = [{"name": name, "timer": "cpu", "elapsed_ms": .1}
              for name in sorted(bench.CPU_REQUIRED)]
    if n:
        stages.extend([{"name": "spatial", "timer": "gpu", "elapsed_ms": .2},
                       {"name": "spatial_runtime", "timer": "cpu", "elapsed_ms": .3}])
        if m:
            stages.extend([{"name": "temporal", "timer": "gpu", "elapsed_ms": .4},
                           {"name": "temporal_runtime", "timer": "cpu", "elapsed_ms": .5}])
    return {"record_type": "measurement", "iteration": i, "sequence": "s", "frame": str(i),
            "timestamp_ns": 100 + i, "sequence_id": i, "input_detections": n,
            "n": n, "m": m, "track_count": 0, "tracks": [], "update_ms": ms,
            "profile_wall_ms": ms, "stages": stages}


class GRAEBenchmarkTest(unittest.TestCase):
    def test_ordered_replay_and_class_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.jsonl"
            meta = {"record_type": "metadata", "detector_classes": CLASSES, "pose_source": "manifest"}
            rows = [meta, frame(0), frame(1), frame(2), frame(0, "second"), frame(1, "second")]
            write_jsonl(source, rows)
            with self.assertRaisesRegex(ValueError, "exactly one sequence"):
                bench.read_sequence(source, None, 2, CONFIG)
            selected, info = bench.read_sequence(source, "s", 2, CONFIG)
            self.assertEqual(selected, rows[1:3])
            self.assertEqual(info["available_frames"], 3)
            self.assertTrue(info["class_table_checked"])
            self.assertEqual(info["pose_sources"], ["manifest"])
            with self.assertRaisesRegex(ValueError, "consecutive frames"):
                bench.read_sequence(source, "second", 3, CONFIG)
            with self.assertRaisesRegex(ValueError, "class table differs"):
                bench.read_sequence(source, "s", 2, dict(CONFIG, object_classes=[{"id": -1, "name": "car"}]))
            self.assertEqual(len(source.read_text().splitlines()), 6)

    def test_replay_invalid_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.jsonl"
            invalid = [
                [frame(1), frame(0)],
                [frame(0), frame(0)],
                [frame(0), frame(0, "second"), frame(1)],
                [frame(0), dict(frame(1), ego_pose=dict(frame(1)["ego_pose"], timestamp_ns=1))],
                [frame(0), dict(frame(1), ego_pose=dict(frame(1)["ego_pose"], reference_frame_id="other"))],
                [frame(0), dict(frame(1), frame_id="lidar")],
                [frame(0), dict(frame(1), detections=[{"class_id": 77}])],
                [frame(0), {"record_type": "error"}],
            ]
            for rows in invalid:
                with self.subTest(rows=rows):
                    write_jsonl(source, rows)
                    with self.assertRaises(ValueError):
                        bench.read_sequence(source, "s", 2, CONFIG)
            source.write_text('{"record_type":"frame","sequence":"s","sequence":"bad"}\n')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                bench.read_sequence(source, "s", 1, CONFIG)

    def test_actual_axes_report_and_skipped_stages(self):
        args = SimpleNamespace(objects=None, profile=True, warmup=0, iterations=3,
                               seed_objects=0, assets={}, replay={})
        meta = {"algorithm": "GRAE3DMOT", "execution": "real_tracker_object_code",
                "mode": "sequence", "warmup": 0, "iterations": 3, "profile": True,
                "seed_objects": 0, "initialization_ms": 2., "gpu": {"name": "fixture"}}
        rows = [measurement(0, 1, 0, 2.), measurement(1, 1, 1, 4.), measurement(2, 0, 1, 6.)]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with patch.object(bench, "collect_environment", return_value={}), contextlib.redirect_stdout(io.StringIO()):
                report = bench.write_report(output, args, [], meta, rows)
            self.assertEqual(report["fps"], 250.)
            self.assertEqual(report["workload"]["n"]["max"], 1)
            self.assertEqual(report["timings_ms"]["gpu.spatial"]["count"], 2)
            self.assertEqual(report["timings_ms"]["gpu.temporal"]["count"], 1)
            self.assertEqual(len(report["by_nm"]), 3)
            with (output / "measurements.csv").open() as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(csv_rows[0]["gpu.temporal_ms"], "")
            self.assertEqual(csv_rows[2]["gpu.spatial_ms"], "")
            self.assertEqual(csv_rows[1]["m"], "1")
            with self.assertRaises(ValueError):
                bench.validate_measurements(args, meta, rows[:2])
            bad = [dict(row) for row in rows]
            bad[2]["stages"] = rows[1]["stages"]
            with self.assertRaisesRegex(ValueError, "Skipped network"):
                bench.validate_measurements(args, meta, bad)
            bad = [dict(row) for row in rows]
            bad[1]["stages"] = []
            with self.assertRaisesRegex(ValueError, "Missing required"):
                bench.validate_measurements(args, meta, bad)
            bad = [dict(row) for row in rows]
            bad[1]["timestamp_ns"] = bad[0]["timestamp_ns"]
            with self.assertRaisesRegex(ValueError, "repeated or retimed"):
                bench.validate_measurements(args, meta, bad)
            args.profile = False
            meta["profile"] = False
            for row in rows:
                row.pop("profile_wall_ms")
                row["stages"] = []
            bench.validate_measurements(args, meta, rows)

    def test_cli_replays_or_constructs_without_mutating_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deploy = root / "deployment.yaml"
            deploy.write_text(yaml.safe_dump(CONFIG))
            model = {"spatial_engine": "spatial.engine", "temporal_engine": "temporal.engine"}
            (root / "model.yaml").write_text(yaml.safe_dump(model))
            (root / "spatial.engine").write_bytes(b"fixture only")
            (root / "temporal.engine").write_bytes(b"fixture only")
            original = root / "source.jsonl"
            write_jsonl(original, [frame(i) for i in range(4)])
            source = original.read_bytes()
            base = [str(deploy), "--benchmark", sys.executable, "--output-dir", str(root / "runs"),
                    "--warmup", "1", "--iterations", "2", "--profile"]
            with patch.object(bench, "execute", return_value=None) as execute:
                bench.main(base + ["--sequence", str(original)])
                args, output, command = execute.call_args.args
                self.assertEqual(command[-3], "--sequence")
                replay = Path(command[-2])
                self.assertEqual(replay.parent, output)
                self.assertEqual([json.loads(l) for l in replay.read_text().splitlines()], [frame(i) for i in range(3)])
                self.assertEqual(args.replay["selected_frames"], 3)
                self.assertEqual(set(args.assets), {"deployment", "model", "spatial_engine", "temporal_engine",
                                                     "benchmark", "sequence"})
                self.assertEqual(original.read_bytes(), source)
                bench.main(base + ["--objects", "0", "--seed-objects", "32"])
                args, output, command = execute.call_args.args
                self.assertEqual(command[-5:], ["--synthetic", "0", "--seed-objects", "32", "--profile"])
                self.assertIsNone(args.replay)
                self.assertFalse((output / "replay.jsonl").exists())
                self.assertEqual(yaml.safe_load(deploy.read_text()), CONFIG)


if __name__ == "__main__":
    unittest.main()
