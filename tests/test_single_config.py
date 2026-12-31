"""Single-file migration, snapshots and composite CLI contracts; no inference."""
import copy
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from algorithm_config import COMPOSITIONS, check, load_config, save_snapshot
from migrate_config import main as migrate_main, migrate_config
from recording_data import read_yaml
from tracking_benchmark import joint_main


def centerpoint():
    return read_yaml(ROOT / "models/centerpoint_voxel/config.example.yaml")


def tracker(kind="grae_3dmot"):
    return read_yaml(ROOT / f"models/{kind}/config.example.yaml")


class SingleConfigTest(unittest.TestCase):
    def test_split_migration_preserves_values_and_asset_owners(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            assets = root / "model"
            assets.mkdir()
            old_model = centerpoint()
            old_model["schema_version"] = 1
            old_model["runtime"].pop("device_id")
            old_model["runtime"].pop("ego_frame_id")
            (assets / "model.yaml").write_text(yaml.safe_dump(old_model))
            source = root / "old.yaml"
            source.write_text("model_config_path: model/model.yaml\ndevice_id: 2\nego_frame_id: vehicle\nscore_threshold: 0.7\n")
            before = {path: path.read_bytes() for path in (source, assets / "model.yaml")}
            migrated = migrate_config("centerpoint_voxel", source)
            self.assertEqual(migrated["postprocess"]["final_threshold"], .7)
            self.assertEqual(migrated["runtime"]["device_id"], 2)
            self.assertEqual(migrated["model"]["head_engine"], str(assets / "assets/rpn_centerhead.engine"))
            self.assertEqual(migrated["model"]["tasks"], old_model["model"]["tasks"])
            self.assertEqual({path: path.read_bytes() for path in before}, before)
            output = root / "new/config.yaml"
            args = ["--kind", "centerpoint_voxel", "-c", str(source), "-o", str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                migrate_main(args)
            self.assertEqual(read_yaml(output), migrated)
            saved = output.read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                migrate_main(args)
            self.assertEqual(output.read_bytes(), saved)

    def test_composite_snapshot_has_no_component_config_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            detector = root / "detector.yaml"
            detector.write_text(yaml.safe_dump(centerpoint()))
            tracking = root / "tracker.yaml"
            tracking.write_text(yaml.safe_dump(tracker("grae_kf")))
            config = migrate_config("centerpoint_grae_kf_cv_predictor", detector, tracking)
            self.assertNotIn("object_classes", config["tracker"])
            self.assertEqual(config["predictor"]["prediction"], dict(horizon_sec=6., rate_hz=10.))
            output = root / "run"
            output.mkdir()
            saved = save_snapshot(output, config)
            self.assertEqual([p.name for p in output.iterdir()], ["config.yaml"])
            self.assertEqual(load_config(saved)["kind"], "centerpoint_grae_kf_cv_predictor")

    def test_all_composite_templates_match_component_kinds(self):
        for kind in COMPOSITIONS:
            with self.subTest(kind=kind):
                config = read_yaml(ROOT / f"models/{kind}/config.example.yaml")
                check(config, kind, template=True)
                invalid = copy.deepcopy(config)
                invalid["tracker"]["runtime"]["ego_frame_id"] = "other"
                with self.assertRaisesRegex(ValueError, "must match"):
                    check(invalid, kind, template=True)

    def test_old_schema_duplicate_keys_and_missing_prediction_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "schema_version 2"):
            check(dict(schema_version=1, kind="grae_3dmot"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.yaml"
            path.write_text("schema_version: 2\nschema_version: 2\nkind: centerpoint_voxel\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_config(path)
        config = dict(schema_version=2, kind="centerpoint_grae_cv_predictor", detector=centerpoint(), tracker=tracker())
        with self.assertRaisesRegex(ValueError, "Predictor"):
            check(config)

    def test_joint_demo_receives_only_complete_config_and_score_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "combined.yaml"
            config = dict(schema_version=2, kind="centerpoint_grae_cv_predictor", detector=centerpoint(),
                          tracker=tracker(), predictor=dict(schema_version=2, kind="cv_predictor",
                          prediction=dict(horizon_sec=6., rate_hz=10.)))
            path.write_text(yaml.safe_dump(config))
            before = path.read_bytes()
            frame = dict(id="a", timestamp_ns=100, sequence_id=0, frame_id="ego", sequence="drive",
                         points=str(root / "a.pcd"), ego_pose=dict(timestamp_ns=100, reference_frame_id="odom",
                         translation=[0,0,0], rotation=[1,0,0,0]))
            with patch("tracking_benchmark.recording_frames", return_value=[frame]), \
                 patch("tracking_benchmark.tracker_assets", return_value={}), \
                 patch("tracking_benchmark.execute") as execute:
                joint_main("centerpoint", ["-c", str(path), "--nus-root", str(root), "--demo", sys.executable,
                    "-o", str(root / "run"), "--score-threshold", ".4"], prediction=True)
            _, output, command = execute.call_args.args
            self.assertEqual(command[2], str(output / "config.yaml"))
            self.assertNotIn("--predictor-config", command)
            self.assertEqual(read_yaml(output / "config.yaml")["detector"]["postprocess"]["final_threshold"], .4)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
