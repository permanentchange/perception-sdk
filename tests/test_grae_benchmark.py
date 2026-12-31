"""GRAE benchmark replay and report contracts; no model inference on CPU CI."""
import json
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from grae_3dmot import benchmark as bench
import tracking_benchmark
from tracking_data import detection_frames
import yaml

CLASSES = [{"id": -1, "name": "car"}, {"id": 9, "name": "barrier"}]
CONFIG = {"schema_version": 2, "kind": "grae_3dmot", "object_classes": CLASSES, "runtime": {"device_id": 0, "ego_frame_id": "ego"},
          "model": {"spatial_engine": "spatial.engine", "temporal_engine": "temporal.engine"},
          "history": {"duration_sec": 0.3}}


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



class GRAEBenchmarkTest(unittest.TestCase):
    def test_shared_detector_frames_preserve_gaps_and_empty_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = dict(frame(0), points=str(root / "a.pcd"), sample_token="a")
            later = dict(frame(1), points=str(root / "b.pcd"), sample_token="b",
                         timestamp_ns=first["timestamp_ns"] + 15_700_000_000)
            later["ego_pose"] = dict(later["ego_pose"], timestamp_ns=later["timestamp_ns"])
            captures = [first, later]
            records = [{"record_type": "metadata"},
                       {"record_type": "measurement", "frame": first["points"],
                        "detections": first["detections"], "detection_count": 1},
                       {"record_type": "measurement", "frame": first["points"],
                        "detections": [], "detection_count": 0},
                       {"record_type": "measurement", "frame": str(later["timestamp_ns"]),
                        "detections": [], "detection_count": 0}]
            write_jsonl(root / "measurements.jsonl", records)
            result = detection_frames(root, captures, CONFIG)
            self.assertEqual([r["timestamp_ns"] for r in result], [r["timestamp_ns"] for r in captures])
            self.assertEqual([len(r["detections"]) for r in result], [1, 0])
            self.assertEqual({r["sequence"] for r in result}, {"s"})

    def test_report_rejects_incomplete_results_before_completion_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = [frame(0), frame(1)]
            write_jsonl(root / "replay.jsonl", inputs)
            rows = [{**r, "record_type": "measurement", "iteration": i, "frame": r["id"],
                     "input_detections": 1, "detection_count": 1, "track_count": 0, "tracks": [],
                     "update_ms": 2., "pipeline_ms": 2., "stages": []} for i, r in enumerate(inputs)]
            args = SimpleNamespace(profile=False, iterations=2, warmup=0, assets={})
            metadata = {"execution": "shared_sdk", "mode": "benchmark", "algorithm": "GRAE3DMOT",
                        "profile": False, "iterations": 2, "warmup": 0,
                        "detector_classes": CLASSES, "supported_class_ids": [-1], "tracker_initialization_ms": 3.}
            with self.assertRaises(ValueError):
                tracking_benchmark.write_report(root, args, [], metadata, rows[:1])
            self.assertFalse((root / "report.json").exists())
            with patch.object(tracking_benchmark, "collect_environment", return_value={}), contextlib.redirect_stdout(io.StringIO()):
                report = tracking_benchmark.write_report(root, args, [], metadata, rows)
            self.assertEqual(report["fps"], 500.)
            self.assertTrue(report["complete"])
            self.assertEqual(set(report["workload"]), {"input_detections", "track_count"})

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

    def test_composite_report_requires_real_total_and_only_profiled_child_times(self):
        for algorithm, api in (("CenterPointGRAE", "ICenterPointGRAETracker"),
                               ("BEVFusionDetGRAE", "IBEVFusionDetGRAETracker")):
            for profile in (False, True):
                with self.subTest(algorithm=algorithm, profile=profile), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    inputs = [frame(0), frame(1)]
                    write_jsonl(root / "replay.jsonl", inputs)
                    rows = [{**r, "record_type": "measurement", "iteration": i, "frame": r["id"],
                             "input_detections": 1, "detection_count": 1, "track_count": 0, "tracks": [],
                             "pipeline_ms": 5., "stages": []} for i, r in enumerate(inputs)]
                    if profile:
                        for row in rows:
                            row.update(infer_ms=3., update_ms=1., detector_profile_wall_ms=2.9,
                                       tracker_profile_wall_ms=.9,
                                       stages=[{"component": component, "name": "work", "timer": "cpu",
                                                "elapsed_ms": .5} for component in ("detector", "tracker")])
                    metadata = {"execution": "shared_sdk", "mode": "benchmark", "algorithm": algorithm,
                                "schema_version": 3, "composite_api": api, "profile": profile,
                                "iterations": 2, "warmup": 0, "initialization_ms": 10.,
                                "detector_classes": CLASSES, "supported_class_ids": [-1]}
                    args = SimpleNamespace(profile=profile, iterations=2, warmup=0, assets={})
                    with self.assertRaisesRegex(ValueError, "composite SDK API"):
                        tracking_benchmark.write_report(root, args, [], dict(metadata, schema_version=2), rows)
                    if not profile:
                        rows[0]["update_ms"] = 0.
                        with self.assertRaisesRegex(ValueError, "require profiling"):
                            tracking_benchmark.write_report(root, args, [], metadata, rows)
                        del rows[0]["update_ms"]
                    self.assertFalse((root / "report.json").exists())
                    with patch.object(tracking_benchmark, "collect_environment", return_value={}), contextlib.redirect_stdout(io.StringIO()):
                        report = tracking_benchmark.write_report(root, args, [], metadata, rows)
                    self.assertEqual(report["schema_version"], 3)
                    self.assertEqual(report["fps"], 200.)
                    self.assertEqual(report["timings_ms"]["pipeline_wall"]["mean"], 5.)
                    self.assertEqual("update_wall" in report["timings_ms"], profile)
                    self.assertEqual("infer_ms" in (root / "measurements.csv").read_text().splitlines()[0], profile)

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

    def test_legacy_and_mixed_tracker_configs_are_rejected(self):
        for config in ({"model_config": "model.yaml"}, dict(CONFIG, model_config="old.yaml"),
                       dict(CONFIG, schema_version=1), dict(CONFIG, model=None)):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "single-file"):
                tracking_benchmark.tracker_model(config)

    def test_cli_replays_or_constructs_without_mutating_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deploy = root / "deployment.yaml"
            deploy.write_text(yaml.safe_dump(CONFIG))
            (root / "spatial.engine").write_bytes(b"fixture only")
            (root / "temporal.engine").write_bytes(b"fixture only")
            original = root / "source.jsonl"
            write_jsonl(original, [frame(i) for i in range(4)])
            source = original.read_bytes()
            base = ["-c", str(deploy), "--demo", sys.executable,
                    "--warmup", "1", "--iterations", "2", "--profile"]
            with patch.object(bench, "execute", return_value=None) as execute:
                bench.main(base + ["--output", str(root / "replay_run"), "--sequence", str(original)])
                args, output, command = execute.call_args.args
                self.assertEqual(command[1], "--benchmark")
                replay = Path(command[3])
                self.assertEqual(replay.parent, output)
                saved = [json.loads(l) for l in replay.read_text().splitlines()]
                self.assertEqual([r["id"] for r in saved], ["0", "1", "2"])
                self.assertEqual([r["detections"] for r in saved], [frame(i)["detections"] for i in range(3)])
                self.assertEqual(set(args.assets), {"deployment", "spatial_engine", "temporal_engine",
                                                     "demo", "sequence"})
                self.assertEqual(original.read_bytes(), source)
                copied = yaml.safe_load((output / "config.yaml").read_text())
                self.assertEqual(copied["model"]["spatial_engine"], str(root / "spatial.engine"))
                self.assertEqual(copied["history"], CONFIG["history"])
                self.assertFalse((root / "model.yaml").exists())
                bench.main(base + ["--output", str(root / "synthetic_run"), "--objects", "0", "--seed-objects", "32"])
                args, output, command = execute.call_args.args
                self.assertEqual(args.executed_warmup, 2)
                saved = [json.loads(l) for l in (output / "replay.jsonl").read_text().splitlines()]
                self.assertEqual([len(r["detections"]) for r in saved], [32, 0, 0, 0])
                self.assertEqual(command[-5:], ["--warmup", "2", "--iterations", "2", "--profile"])
                self.assertEqual(yaml.safe_load(deploy.read_text()), CONFIG)


if __name__ == "__main__":
    unittest.main()
