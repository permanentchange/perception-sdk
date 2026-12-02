import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

TOOL = Path(__file__).resolve().parents[1] / "tools/convert_bevfusion_det_model.py"


class ModelConfigTest(unittest.TestCase):
    def test_convert_without_export_or_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = root / "existing"
            old.mkdir()
            graph = dict(format="tensorrt", file="camera.engine",
                         inputs={"input": {"dtype": "float32", "shape": [1], "reference": "input"}},
                         outputs={"output": {"dtype": "float32", "shape": [1]}})
            model = dict(kind="bevfusion_det", architecture="experiment", deployment_format_version=1,
                         source_contract="missing/export.yaml", validation={"passed": False},
                         graphs={name: dict(graph, file=name + ".engine") for name in
                                 ("camera", "bev_features", "query_decoder")},
                         execution_plan=[{"id": "query_decoder", "inputs": {
                             "query_ids": "selector.ids", "input": "bev_features.output"}}],
                         cameras={"slots": [f"camera_image_{i}" for i in range(5)]},
                         classes=[{"id": i, "name": str(i)} for i in range(9)])
            model["graphs"]["lidar_sparse"] = {"format": "libspconv", "file": "lidar_sparse.onnx"}
            src = old / "model.yaml"
            src.write_text(yaml.safe_dump(model))
            original = src.read_bytes()
            for item in model["graphs"].values():
                (old / item["file"]).write_bytes(b"existing asset")
            cmd = [sys.executable, "-B", str(TOOL), "--model-config", str(src)]
            subprocess.run(cmd, cwd=root, check=True)
            output = root / "test_outputs/bevfusion_det/model.yaml"
            new = yaml.safe_load(output.read_text())
            self.assertEqual(set(new), {"kind", "deployment_format_version", "graphs", "query_inputs", "cameras", "classes"})
            self.assertEqual(new["query_inputs"], {"input": "output"})
            for name, item in new["graphs"].items():
                self.assertEqual((output.parent / item["file"]).resolve(), old / model["graphs"][name]["file"])
            self.assertEqual(new["graphs"]["camera"]["inputs"]["input"], {"dtype": "float32", "shape": [1]})
            self.assertEqual(src.read_bytes(), original)
            self.assertNotEqual(subprocess.run(cmd, cwd=root, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
