import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from bevfusion_det_fixture import manifest

TOOL = Path(__file__).resolve().parents[1] / "tools/convert_bevfusion_det_model.py"


class ModelConfigTest(unittest.TestCase):
    def test_convert_without_export_or_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = root / "existing"
            old.mkdir()
            model=manifest(deployment=True)
            src = old / "model.yaml"
            src.write_text(yaml.safe_dump(model))
            original = src.read_bytes()
            for item in model["graphs"].values():
                (old / item["file"]).write_bytes(b"existing asset")
            cmd = [sys.executable, "-B", str(TOOL), "--model-config", str(src)]
            subprocess.run(cmd, cwd=root, check=True)
            output = root / "test_outputs/bevfusion_det/model.yaml"
            new = yaml.safe_load(output.read_text())
            self.assertEqual(set(new), {"kind", "deployment_format_version", "graphs", "query_inputs", "cameras", "classes", "model_spec", "source_provenance"})
            self.assertEqual(new["query_inputs"], {"features":"features","local_scores":"local_scores"})
            for name, item in new["graphs"].items():
                self.assertEqual((output.parent / item["file"]).resolve(), old / model["graphs"][name]["file"])
            self.assertEqual(new["graphs"]["camera"]["inputs"]["camera_mask"], {"dtype": "float32", "shape": [2]})
            self.assertEqual(new["model_spec"],model["model_spec"])
            self.assertEqual(src.read_bytes(), original)
            self.assertNotEqual(subprocess.run(cmd, cwd=root, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
