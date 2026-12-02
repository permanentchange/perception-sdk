"""Lightweight Engine build contract; no CUDA or TensorRT required."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_bevfusion_det_engines import build


class EngineBuildTest(unittest.TestCase):
    def test_selected_precision_and_lightweight_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "export"
            source.mkdir()
            spec = {"dtype": "float32", "shape": [1], "reference": "unused"}
            graphs = {}
            for name in ("camera", "bev_features", "query_decoder", "lidar_sparse"):
                filename = name + ".onnx"
                (source / filename).write_bytes(b"onnx")
                graphs[name] = dict(file=filename, format="libspconv" if name == "lidar_sparse" else "onnx",
                                    inputs={"input": spec}, outputs={"output": spec})
            export = dict(format_version=1, graphs=graphs,
                          execution_plan=[dict(id="query_decoder", inputs={"query_ids": "selector.ids",
                                                                           "input": "bev_features.output"})],
                          classes=[dict(id=0, name="example")], cameras={"slots": ["camera"]})
            (source / "export.yaml").write_text(yaml.safe_dump(export))

            def fake_build(command, **kwargs):
                engine = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--saveEngine="))
                Path(engine).write_bytes(b"engine")
                return subprocess.CompletedProcess(command, 0)

            for precision in ("fp32", "fp16"):
                output = root / precision
                with patch("build_bevfusion_det_engines.subprocess.run", side_effect=fake_build) as run:
                    path = build(source, output, precision, sys.executable, 2048, 3, 0)
                    self.assertEqual(run.call_count, 3)
                    for call in run.call_args_list:
                        command = call.args[0]
                        self.assertEqual("--fp16" in command, precision == "fp16")
                        self.assertIn("--noTF32", command)
                        self.assertIn("--skipInference", command)
                        self.assertFalse(any("lidar_sparse.onnx" in arg for arg in command))
                model = yaml.safe_load(path.read_text())
                self.assertEqual(model["query_inputs"], {"input": "output"})
                self.assertEqual(model["graphs"]["camera"]["inputs"]["input"],
                                 {"dtype": "float32", "shape": [1]})
                self.assertEqual((output / "assets/lidar_sparse.onnx").read_bytes(), b"onnx")
                self.assertFalse((output / "SHA256SUMS").exists())
                with self.assertRaises(ValueError):
                    build(source, output, precision, sys.executable, 2048, 3, 0)

            failed = root / "failed"
            with patch("build_bevfusion_det_engines.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 1)):
                with self.assertRaises(RuntimeError):
                    build(source, failed, "fp32", sys.executable, 2048, 3, 0)
            self.assertTrue((failed / "camera.build.log").is_file())
            self.assertFalse((failed / "model.yaml").exists())


if __name__ == "__main__":
    unittest.main()
