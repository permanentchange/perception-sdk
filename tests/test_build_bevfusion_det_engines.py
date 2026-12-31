"""V2 Engine build contract; no CUDA or TensorRT required."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bevfusion_det.deploy import build
from bevfusion_det.bevfusion_det_contract import validate_contract
from bevfusion_det_fixture import manifest

def template():
    return dict(schema_version=2, kind="bevfusion_det", runtime=dict(device_id=0, ego_frame_id="ego", point_cloud_frame_id="ego", T_ego_from_point_cloud=[0,0,0,1,0,0,0], cameras=[dict(id=slot, T_ego_from_camera=[0,0,0,1,0,0,0], source=dict(model="pinhole",width=16,height=9,intrinsic=[10,10,8,4]), preprocessing=dict(resize=dict(width=12,height=8),normalize=dict(mean=[1,2,3],std=[2,4,8]))) for slot in ("left","right")]))



class EngineBuildTest(unittest.TestCase):
    def test_selected_precision_and_v2_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "export"
            source.mkdir()
            export=manifest()
            for graph in export['graphs'].values():
                (source/graph['file']).write_bytes(b'onnx')
            (source / "export.yaml").write_text(yaml.safe_dump(export))
            original = {p.name:p.read_bytes() for p in source.iterdir()}

            def fake_build(command, **kwargs):
                engine = next(arg.split("=", 1)[1] for arg in command if arg.startswith("--saveEngine="))
                Path(engine).write_bytes(b"engine")
                return subprocess.CompletedProcess(command, 0)

            for precision in ("fp32", "fp16"):
                output = root / precision
                with patch("bevfusion_det.deploy.subprocess.run", side_effect=fake_build) as run:
                    path = build(source, output, precision, sys.executable, 2048, 3, 0, template())
                    self.assertEqual(run.call_count, 3)
                    for call in run.call_args_list:
                        command = call.args[0]
                        self.assertEqual("--fp16" in command, precision == "fp16")
                        self.assertIn("--noTF32", command)
                        self.assertIn("--skipInference", command)
                        self.assertFalse(any("lidar_sparse.onnx" in arg for arg in command))
                complete = yaml.safe_load(path.read_text())
                model = validate_contract(dict(complete["model"], kind="bevfusion_det"), deployment=True)
                self.assertEqual(model["query_inputs"], {"features":"features","local_scores":"local_scores"})
                self.assertEqual(model["graphs"]["camera"]["inputs"]["camera_mask"],
                                 {"dtype": "float32", "shape": [2]})
                self.assertEqual((output / "assets/lidar_sparse.onnx").read_bytes(), b"onnx")
                self.assertFalse((output / "SHA256SUMS").exists())
                self.assertEqual(model['deployment_format_version'],2)
                self.assertEqual(model['model_spec'],{k:v for k,v in export['model_spec'].items() if k not in ('crop_keep','norm_mean','norm_std')})
                self.assertEqual(model['source_provenance']['format_version'],2)
                self.assertEqual({p.name:p.read_bytes() for p in source.iterdir()}, original)
                for graph in model["graphs"].values():
                    self.assertTrue((output / graph["file"]).is_file())
                with self.assertRaises(ValueError):
                    build(source, output, precision, sys.executable, 2048, 3, 0, template())

            failed = root / "failed"
            with patch("bevfusion_det.deploy.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 1)):
                with self.assertRaises(RuntimeError):
                    build(source, failed, "fp32", sys.executable, 2048, 3, 0, template())
            self.assertTrue((failed / "camera.build.log").is_file())
            self.assertFalse((failed / "config.yaml").exists())

    def test_v1_is_rejected_before_build(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "export"
            source.mkdir()
            export = manifest()
            export["format_version"] = 1
            (source / "export.yaml").write_text(yaml.safe_dump(export))
            output = root / "out"
            with patch("bevfusion_det.deploy.subprocess.run") as run:
                with self.assertRaisesRegex(ValueError, "V1 is unsupported"):
                    build(source, output, "fp16", sys.executable, 2048, 3, 0, template())
                run.assert_not_called()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
