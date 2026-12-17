import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import yaml

TOOL = Path(__file__).resolve().parents[1] / "tools" / "bevfusion_det" / "run_bevfusion_det_xtreme1.py"


class RunnerTest(unittest.TestCase):
    def test_threshold_reruns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "test_outputs/bevfusion_det/prepared"
            prepared.mkdir(parents=True)
            runtime = prepared / "runtime.yaml"
            original = ("model_config: ../../../model.yaml\nscore_threshold: 0.05\n"
                        "point_cloud_frame_id: lidar\nego_frame_id: ego\n"
                        "T_ego_from_point_cloud: [0, 0, 0, 1, 0, 0, 0]\n")
            runtime.write_text(original)
            (prepared / "jobs.yaml").write_text("- {id: '123', phase: xtreme1, frame: 123.frame.yaml}\n")
            (prepared / "123.frame.yaml").write_text("points: cloud.bin\n")
            np.array([[4, 0, 0, 1, 1]], dtype="<f4").tofile(prepared / "cloud.bin")
            demo = root / "demo"
            demo.write_text(f"#!{sys.executable}\n" + '''import json, sys, yaml
from pathlib import Path
assert sys.argv[1] == "--batch"
config = yaml.safe_load(Path(sys.argv[2]).read_text())
assert Path(config["model_config"]).is_absolute()
assert Path(sys.argv[3]).name == "jobs.yaml"
metadata = {"record_type": "metadata", "classes": [{"id": 0, "name": "vehicle.general"}]}
detections = [{"class_id": 0, "score": 0.8, "box": [4, 0, 0, 4, 2, 1.5, 0]}]
row = {"record_type": "inference", "id": "123", "success": True, "elapsed_ms": 85,
       "detections": [d for d in detections if d["score"] >= config["score_threshold"]]}
Path(sys.argv[4]).write_text(json.dumps(metadata) + "\\n" + json.dumps(row) + "\\n")
Path(sys.argv[4] + ".summary.yaml").write_text("failure_count: 0\\n")
''')
            demo.chmod(0o755)
            cmd = [sys.executable, str(TOOL), "--prepared-dir", str(prepared), "--demo", str(demo)]
            for threshold, expected in ((0.05, 1), (0.9, 0)):
                output = root / f"score-{threshold}"
                result = subprocess.run(cmd + ["--score-threshold", str(threshold), "--output-dir", str(output)],
                                        check=True, capture_output=True, text=True)
                self.assertIn(f"{expected} detections", result.stdout)
                config = yaml.safe_load((output / "runtime.yaml").read_text())
                self.assertEqual(config["score_threshold"], threshold)
                self.assertEqual(config["model_config"], str(root / "model.yaml"))
                row = json.loads((output / "detections.jsonl").read_text().splitlines()[1])
                self.assertEqual(len(row["detections"]), expected)
                with Image.open(output / "123.bev.png") as image:
                    self.assertEqual(image.size, (1200, 1244))
                    self.assertEqual(image.getpixel((600, 584)), (255, 165, 0) if expected else (0, 0, 0))
            self.assertEqual(runtime.read_text(), original)
            for _ in range(2):
                subprocess.run([sys.executable, str(TOOL), "--demo", str(demo)],
                               cwd=root, check=True, capture_output=True, text=True)
            runs = list((root / "test_outputs/bevfusion_det/runs").iterdir())
            self.assertEqual(len(runs), 2)
            for run in runs:
                self.assertTrue(run.name.startswith("score-0.3-"))
                self.assertEqual(yaml.safe_load((run / "runtime.yaml").read_text())["score_threshold"], 0.3)
            other = root / "other"
            other.mkdir()
            subprocess.run(cmd + ["--score-threshold", "0.5"], cwd=other, check=True, capture_output=True, text=True)
            self.assertEqual(len(list((other / "test_outputs/bevfusion_det/runs").iterdir())), 1)
            override = root / "override.yaml"
            target = root / "override-run"
            subprocess.run(cmd + ["--score-threshold", "0.5", "--model-config", str(override),
                                  "--output-dir", str(target)], check=True, capture_output=True, text=True)
            self.assertEqual(yaml.safe_load((target / "runtime.yaml").read_text())["model_config"], str(override))
            self.assertFalse((prepared / "runs").exists())
            fail = subprocess.run(cmd + ["--score-threshold", "1.1"], capture_output=True, text=True)
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("--score-threshold", fail.stderr)


if __name__ == "__main__":
    unittest.main()
