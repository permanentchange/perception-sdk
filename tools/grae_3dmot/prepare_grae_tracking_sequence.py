#!/usr/bin/env python3
"""Prepare application manifests from explicit scene/sample metadata (no inference).

Supports the existing local nuScenes-style PCD/JPEG exports with nanosecond
metadata, not official nuScenes microsecond timestamps or raw LiDAR BINs.
BEVFusion sensor conversion reuses prepare_bevfusion_det_xtreme1.
"""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def table(directory, name):
    rows = json.loads((directory / f"{name}.json").read_text())
    result = {row["token"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {name} tokens")
    return result


def scene_frames(root, metadata, scene_name, start, count):
    scenes = table(metadata, "scene")
    matches = [s for s in scenes.values() if s["name"] == scene_name]
    if len(matches) != 1:
        raise ValueError("Expected exactly one scene with this name")
    scene = matches[0]
    samples = table(metadata, "sample")
    sensor_data = table(metadata, "sample_data")
    lidar = {}
    for record in sensor_data.values():
        if record.get("channel") == "lidar_point_cloud_0":
            if record["sample_token"] in lidar:
                raise ValueError("Duplicate LiDAR sample")
            lidar[record["sample_token"]] = record
    ordered, seen = [], set()
    token, previous, previous_time = scene["first_sample_token"], "", -1
    while token:
        if token in seen:
            raise ValueError("Cyclic scene sample chain")
        seen.add(token)
        sample = samples[token]
        stamp = sample["timestamp"]
        if (sample["scene_token"] != scene["token"] or sample["prev"] != previous
                or type(stamp) is not int or not previous_time < stamp <= 2**63 - 1):
            raise ValueError("Inconsistent scene/sample timestamps or links")
        record = lidar[token]
        filename = Path(record["filename"])
        if filename.is_absolute() or ".." in filename.parts:
            raise ValueError("Expected dataset-relative LiDAR path")
        # Some local exports index a converted BIN alongside the original PCD.
        # Select that same timestamp sibling, never fabricate or convert points.
        pcd = (root / filename).with_suffix(".pcd")
        if (not pcd.is_file() or pcd.suffix != ".pcd" or pcd.stem != str(stamp)
                or record["timestamp"] != stamp):
            raise ValueError("Expected synchronized timestamp-named PCD and ns metadata")
        ordered.append({"id": str(stamp), "timestamp_ns": stamp, "pcd": str(pcd)})
        previous, previous_time, token = token, stamp, sample["next"]
    if len(ordered) != scene["nbr_samples"] or previous != scene["last_sample_token"]:
        raise ValueError("Scene length/end token differs from sample chain")
    selected = ordered[start:start + count]
    if len(selected) != count:
        raise ValueError("Requested frame range exceeds scene")
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("centerpoint", "bevfusion_det"), required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--timestamps-are-ns", action="store_true", required=True,
                        help="Explicitly confirm this export uses ns (official nuScenes uses us)")
    parser.add_argument("--detector-config", type=Path, help="Existing CenterPoint deployment YAML")
    parser.add_argument("--model-config", type=Path, help="BEVFusionDet model manifest; class names are used unchanged")
    parser.add_argument("--tracker-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.start < 0 or args.count < 1:
        parser.error("start must be nonnegative, count must be positive")
    source = args.detector_config if args.backend == "centerpoint" else args.model_config
    if source is None or not source.is_file() or not args.tracker_config.is_file():
        parser.error("Provide existing backend config and tracker config")
    root, metadata, output = args.dataset_root.resolve(), args.metadata_dir.resolve(), args.output_dir.resolve()
    if output.exists():
        parser.error("Output exists; choose a new directory")
    frames = scene_frames(root, metadata, args.scene, args.start, args.count)
    sequence = {"id": args.scene, "reference_frame_id": "stationary_test_reference", "frames": frames}
    output.mkdir(parents=True)
    options = ["--static-ego"]
    if args.backend == "centerpoint":
        detector_config = args.detector_config.resolve()
        options.append("--assume-ego")
    else:
        # Select source files via links only; the established tool owns all
        # PCD/JPEG/calibration reading and prepared jobs/runtime generation.
        subset = output / "selected_raw"
        for name in ["lidar_point_cloud_0", "camera_config"] + [f"camera_image_{i}" for i in range(5)]:
            (subset / name).mkdir(parents=True)
            suffix = ".pcd" if name == "lidar_point_cloud_0" else ".json" if name == "camera_config" else ".jpg"
            for frame in frames:
                path = root / "samples" / name / (frame["id"] + suffix)
                if not path.is_file():
                    raise ValueError(f"Missing synchronized source: {path}")
                (subset / name / path.name).symlink_to(path)
        from bevfusion_det.prepare_bevfusion_det_xtreme1 import main as prepare_sensors
        prepare_sensors(["--data-dir", str(subset), "--model-config", str(args.model_config.resolve()),
                         "--output-dir", str(output / "prepared"), "--score-threshold", "0.3"])
        sequence["jobs"] = str(output / "prepared/jobs.yaml")
        for frame in frames:
            del frame["pcd"]
        detector_config = output / "prepared/runtime.yaml"
    # JSON is a YAML subset, preserves int64 ns exactly, and needs no new parser.
    manifest = output / "sequences.yaml"
    manifest.write_text(json.dumps({"sequences": [sequence]}, indent=2) + "\n")
    (output / "smoke.json").write_text(json.dumps({
        "detector_config": str(detector_config), "tracker_config": str(args.tracker_config.resolve()),
        "sequence": str(manifest), "options": options, "require_nonempty": True}, indent=2) + "\n")
    (output / "provenance.json").write_text(json.dumps({
        "dataset_root": str(root), "metadata_dir": str(metadata), "scene": args.scene,
        "start": args.start, "count": args.count, "timestamp_unit": "ns",
        "pose_source": "NOT measured; explicitly requires --static-ego",
        "timestamp_source": "sample.json and synchronized sample_data.json", "backend": args.backend}, indent=2) + "\n")
    print(f"Prepared {manifest}; STATIC EGO ASSUMPTION required, not measured vehicle poses")


if __name__ == "__main__":
    main()
