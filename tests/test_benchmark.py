"""Report math and CLI contracts without requiring model assets or a GPU."""
import contextlib
import io
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_common import stats, write_report, prepare_run
from bevfusion_det import benchmark as benchmark_bevfusion_det
from centerpoint_voxel import benchmark as benchmark_centerpoint_voxel
import yaml


class BenchmarkTest(unittest.TestCase):
    def test_direct_cli_from_other_directory(self):
        root = Path(__file__).resolve().parents[1]
        for path in (
            "tools/bevfusion_det/benchmark.py",
            "tools/centerpoint_voxel/benchmark.py",
            "tools/grae_3dmot/benchmark.py",
        ):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ)
                env.pop("PYTHONPATH", None)
                result = subprocess.run([sys.executable, "-B", str(root / path), "--help"],
                                        cwd=tmp, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--profile", result.stdout)

    def test_statistics(self):
        result = stats([4., 1., 3., 2.])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["mean"], 2.5)
        self.assertAlmostEqual(result["std"], 1.118033988749895)
        self.assertEqual(result["p50"], 2.5)
        self.assertAlmostEqual(result["p95"], 3.85)
        self.assertAlmostEqual(result["p99"], 3.97)
        self.assertEqual(stats([7.])["std"], 0.)
        for values in ([], [float("nan")], [-1.]):
            with self.assertRaises(ValueError):
                stats(values)

    def test_report_and_absent_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            args = SimpleNamespace(iterations=2, profile=True, inputs=[output / "cloud.pcd"])
            metadata = {"algorithm": "test", "initialization_ms": 1, "gpu": {"name": "GPU"}}
            rows = [{"record_type": "measurement", "iteration": i, "frame": "a,b", "input_points": 10,
                     "detection_count": 0, "infer_ms": ms, "profile_wall_ms": ms,
                     "stages": ([{"timer": "gpu", "name": "stage", "elapsed_ms": .1}] if i == 0 else [])}
                    for i, ms in enumerate([2., 4.])]
            with patch("benchmark_common.subprocess.run", side_effect=OSError("no GPU")), contextlib.redirect_stdout(io.StringIO()):
                report = write_report(output, args, [], metadata, rows)
            self.assertAlmostEqual(report["fps"], 1000/3)
            self.assertEqual(report["timings_ms"]["gpu.stage"]["count"], 1)
            self.assertEqual(json.loads((output / "report.json").read_text())["timings_ms"]["infer_wall"]["count"], 2)
            import csv
            with (output / "measurements.csv").open() as stream:
                csv_rows = list(csv.DictReader(stream))
            self.assertEqual(csv_rows[0]["frame"], "a,b")
            self.assertEqual(csv_rows[1]["gpu.stage_ms"], "")
            with self.assertRaises(ValueError):
                write_report(output, args, [], metadata, rows[:1])

    def test_explicit_directory_is_exact_and_exclusive(self):
        from cli_common import ArgumentParser
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run"
            args = SimpleNamespace(iterations=1, demo=Path(sys.executable), output=target)
            first = prepare_run(args, ArgumentParser(), "test")
            self.assertEqual(first, target)
            (first / "keep").write_text("keep")
            with self.assertRaises(FileExistsError):
                prepare_run(args, ArgumentParser(), "test")
            self.assertEqual((first / "keep").read_text(), "keep")

    def test_default_directory_is_unique(self):
        from cli_common import create_output_dir
        with tempfile.TemporaryDirectory() as tmp:
            first = create_output_dir(None, parent=Path(tmp), prefix="run-")
            second = create_output_dir(None, parent=Path(tmp), prefix="run-")
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, Path(tmp))

    def test_cli_aliases_and_no_implicit_abbreviations(self):
        from cli_common import ArgumentParser, add_config, add_input, add_output
        parser = ArgumentParser()
        sub = parser.add_subparsers(dest="command", required=True).add_parser("run")
        add_config(sub, required=True)
        add_input(sub, required=True)
        add_output(sub)
        sub.add_argument("--iterations", "-n", type=int)
        short = parser.parse_args(["run", "-c", "a", "-i", "b", "-o", "c", "-n", "2"])
        long = parser.parse_args(["run", "--config", "a", "--input", "b", "--output", "c", "--iterations", "2"])
        self.assertEqual(vars(short), vars(long))
        for invalid in ("--conf", "--runtime"):
            with self.subTest(option=invalid), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["run", invalid, "a", "-i", "b"])

    def test_bev_cli_reads_recording_and_disables_dumps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "prepared";prepared.mkdir()
            runtime = {"score_threshold": .05, "diagnostic_directory": "dump",
                        "point_cloud_frame_id": "lidar", "ego_frame_id": "ego",
                        "T_ego_from_point_cloud": [0, 0, 0, 1, 0, 0, 0]}
            original = dict(schema_version=2, kind="bevfusion_det", model={"classes": [{"id": 0, "name": "car"}]}, runtime=runtime)
            (prepared / "config.yaml").write_text(yaml.safe_dump(original))
            frames = [{"id": str(i), "timestamp_ns": i, "lidar_timestamp_ns": i,
                       "sequence_id": i, "points": str(root / f"{i}.pcd"), "images": []} for i in range(2)]
            with patch.object(benchmark_bevfusion_det, "execute", return_value=None) as execute, \
                 patch.object(benchmark_bevfusion_det, "recording_inputs", return_value=(runtime, frames)):
                benchmark_bevfusion_det.main(["--config", str(prepared / "config.yaml"),
                    "--nus-root", str(root), "--demo", sys.executable, "--score-threshold", ".3",
                    "--output", str(root / "runs"), "--mode", "sequence", "--profile"])
            args, output, cmd = execute.call_args.args
            saved = yaml.safe_load((output / "config.yaml").read_text())
            runtime = saved["runtime"]
            self.assertEqual(runtime["score_threshold"], .3)
            self.assertNotIn("diagnostic_directory", runtime)
            self.assertEqual(saved["model"], original["model"])
            self.assertEqual(yaml.safe_load((prepared / "config.yaml").read_text()), original)
            jobs = yaml.safe_load((output / "jobs.yaml").read_text())
            self.assertEqual(len(jobs), 2)
            self.assertTrue(all(Path(j["frame"]).is_absolute() for j in jobs))
            self.assertEqual(cmd[-3:], ["10", "2", "--profile"])

    def test_centerpoint_cli_single_sequence_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployment = root / "deployment.yaml"
            deployment.write_text(yaml.safe_dump({"schema_version": 2, "kind": "centerpoint_voxel", "model": {"sparse_onnx": "sparse.onnx", "head_engine": "head.engine"}, "runtime": {"ego_frame_id": "ego"}, "postprocess": {"final_threshold": .1}}))
            inputs = root / "inputs";inputs.mkdir()
            for name in ("b.pcd", "a.pcd", "ignore.bin", "ignore.txt"):
                (inputs / name).touch()
            for mode, expected in (("single", 1), ("sequence", 2)):
                with patch.object(benchmark_centerpoint_voxel, "execute", return_value=None) as execute:
                    benchmark_centerpoint_voxel.main(["-c", str(deployment), "--pcd-dir", str(inputs), "--demo", sys.executable,
                        "--output", str(root / mode), "--mode", mode, "--device-input"])
                command = execute.call_args.args[2]
                self.assertIn("--device-input", command)
                selected = command[command.index("--device-input")+1:]
                self.assertEqual(len(selected), expected)
                self.assertEqual(Path(selected[0]).name, "a.pcd")

    def test_centerpoint_overrides_use_snapshot_and_frame_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployment = root / "deployment.yaml"
            original = yaml.safe_dump({"schema_version": 2, "kind": "centerpoint_voxel", "model": {"sparse_onnx": "sparse.onnx", "head_engine": "head.engine"}, "runtime": {"ego_frame_id": "ego"}, "postprocess": {"final_threshold": .1}})
            deployment.write_text(original)
            inputs = root / "inputs"
            inputs.mkdir()
            for name in ("a.pcd", "b.pcd"):
                (inputs / name).touch()
            with patch.object(benchmark_centerpoint_voxel, "execute", return_value=None) as execute:
                benchmark_centerpoint_voxel.main(["-c", str(deployment), "--pcd-dir", str(inputs),
                    "--demo", sys.executable, "-o", str(root / "run"),
                    "--score-threshold", ".3", "--frame", "b", "--mode", "sequence"])
            args, output, command = execute.call_args.args
            self.assertEqual(command[2], str(output / "config.yaml"))
            effective = yaml.safe_load(Path(command[2]).read_text())
            self.assertEqual(effective["postprocess"]["final_threshold"], .3)
            self.assertEqual(command[-1], str(inputs / "b.pcd"))
            self.assertEqual(args.iterations, 1)
            self.assertEqual(deployment.read_text(), original)


if __name__ == "__main__":
    unittest.main()
