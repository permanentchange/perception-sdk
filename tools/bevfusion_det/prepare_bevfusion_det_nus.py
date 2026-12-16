#!/usr/bin/env python3
"""Prepare local nuScenes-style Recording exports for BEVFusionDet V2.

Uses sample/sample_data/sensor/calibrated_sensor token relations, not matching
filenames or hard-coded recording tokens. Expects nanosecond metadata, PCD and
JPEG/PNG images, not the official nuScenes dataset's microseconds and BINs.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

from PIL import Image
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import read_yaml, validate_contract
from bevfusion_det.prepare_bevfusion_det_xtreme1 import read_pcd

# BF1111's confirmed slot order for the local Recording camera layout.
DEFAULT_SLOT_MAP = {
    "camera_image_0": "CAM_BACK",
    "camera_image_1": "CAM_FRONT",
    "camera_image_2": "CAM_FRONT_EXT",
    "camera_image_3": "CAM_LEFT",
    "camera_image_4": "CAM_RIGHT",
}
LIDAR_CHANNEL = "LIDAR"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, label):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    require(type(value) is int and 0 <= value <= 2**63 - 1,
            f"{label}: expected nonnegative int64, got {value!r}")
    return value


def table(root, name):
    rows = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    require(isinstance(rows, list), f"{name}.json: expected JSON array")
    result = {}
    for row in rows:
        require(isinstance(row, dict), f"{name}.json: expected object row")
        token = row.get("token")
        require(isinstance(token, str) and token and token not in result,
                f"{name}.json: missing/duplicate token {token!r}")
        result[token] = row
    return result


def by_slot(entries, name, slots):
    require(isinstance(entries, list), f"{name}: expected list")
    result = {}
    for entry in entries:
        slot = entry["id"]
        require(slot in slots and slot not in result, f"{name}: unknown/duplicate slot {slot}")
        result[slot] = entry
    return result


def input_sizes(runtime, slots):
    """Use the supplied calibration, never estimate rectified K' from raw K/D."""
    require(not runtime.get("disabled_camera_ids"), "Recording conversion requires all model cameras enabled")
    cameras = by_slot(runtime.get("cameras", []), "cameras", slots)
    matrices = by_slot(runtime.get("model_calibrations", []), "model_calibrations", slots)
    undistortions = by_slot(runtime.get("camera_undistortions", []), "camera_undistortions", slots)
    require(bool(cameras) != bool(matrices) and set(cameras or matrices) == set(slots),
            "Provide one complete calibration representation in runtime.yaml")
    require(not undistortions or cameras, "camera_undistortions requires cameras")
    sizes = {}
    for slot, entry in (cameras or matrices).items():
        width = integer(entry["width"], f"{slot} width")
        height = integer(entry["height"], f"{slot} height")
        require(width > 0 and height > 0, f"{slot}: invalid rectified image size")
        if cameras:
            k = entry["intrinsic"]
            require(len(k) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in k)
                    and k[0] > 0 and k[1] > 0, f"{slot}: supply valid rectified intrinsics")
        if slot in undistortions:
            raw = undistortions[slot]
            require(raw.get("model") == "opencv_fisheye", f"{slot}: unsupported distortion model")
            width = integer(raw["source_width"], f"{slot} source_width")
            height = integer(raw["source_height"], f"{slot} source_height")
            require(width > 0 and height > 0, f"{slot}: invalid raw image size")
        sizes[slot] = (width, height)
    return sizes


def resolve_record(record, sensors, calibrations):
    for key in ("valid", "is_valid"):
        if key in record:
            require(record[key] is True or type(record[key]) is int and record[key] == 1,
                    f"{record['token']}: invalid sample_data ({key})")
    sensor, calibration = record.get("sensor_token"), record.get("calibrated_sensor_token")
    if calibration:
        require(calibration in calibrations, f"{record['token']}: unknown calibration {calibration}")
        resolved = calibrations[calibration]["sensor_token"]
        require(not sensor or sensor == resolved, f"{record['token']}: sensor/calibration token mismatch")
        sensor = resolved
    require(sensor in sensors, f"{record['token']}: unknown/missing sensor token")
    if not calibration:
        candidates = [token for token, row in calibrations.items() if row.get("sensor_token") == sensor]
        require(len(candidates) <= 1, f"{record['token']}: ambiguous calibration for {sensor}")
        calibration = candidates[0] if candidates else None
    return sensor, calibration


def source_file(root, directories, record, sensor_info, calibration_info, known_channel=None):
    """Resolve explicit file references inside this export's sensor directories."""
    names = {record[key] for key in ("filename", "file_name", "file_path", "path", "file")
             if isinstance(record.get(key), str) and record[key]}
    require(len(names) == 1, f"{record['token']}: missing/ambiguous filename")
    path = Path(names.pop())
    hints = {row[key] for row in (record, sensor_info, calibration_info)
             for key in ("channel", "name", "sensor_name")
             if isinstance(row.get(key), str) and row[key] in directories}
    if known_channel is not None:
        hints.add(known_channel)
    require(len(hints) <= 1, f"{record['token']}: inconsistent sensor channel {hints}")
    candidates = [path] if path.is_absolute() else [root / path, root / "samples" / path] + [
        directory / path for directory in directories.values()]
    found = set()
    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        for channel, directory in directories.items():
            if directory in resolved.parents and (not hints or channel in hints):
                found.add((channel, resolved))
    require(len(found) == 1, f"{record['token']}: expected one explicit file under samples/: {path}; "
            "if ambiguous, specify --sensor-map")
    return found.pop()


def prepare(args):
    root = args.dataset_root.resolve(strict=True)
    output = args.output_dir.absolute()
    require(not output.exists() and not output.is_symlink(), f"Output already exists: {output}")

    runtime_path = args.runtime.resolve(strict=True)
    runtime = read_yaml(runtime_path)
    require(isinstance(runtime, dict), "runtime.yaml: expected mapping")
    model = (args.model_config.resolve() if args.model_config else
             (runtime_path.parent / runtime["model_config"]).resolve())
    slots = validate_contract(read_yaml(model), deployment=True)["model_spec"]["camera_slots"]
    slot_map = read_yaml(args.slot_map) if args.slot_map else DEFAULT_SLOT_MAP
    require(isinstance(slot_map, dict) and set(slot_map) == set(slots)
            and all(isinstance(v, str) and v and Path(v).name == v and v not in (".", "..", LIDAR_CHANNEL)
                    for v in slot_map.values())
            and len(set(slot_map.values())) == len(slots),
            "Expected one-to-one --slot-map (model camera slot -> physical camera directory)")
    slot_map = {slot: slot_map[slot] for slot in slots}
    channels = set(slot_map.values()) | {LIDAR_CHANNEL}
    directories = {channel: (root / "samples" / channel).resolve(strict=True) for channel in channels}
    require(all(d.is_dir() and root in d.parents for d in directories.values())
            and len(set(directories.values())) == len(directories), "Invalid sensor directories")

    runtime["model_config"] = str(model)
    # The prior local Recording's PCD is already Ego-aligned. Never apply a
    # calibrated_sensor LiDAR transform a second time.
    require(runtime.get("model_frame_id") == runtime.get("ego_frame_id") == "ego"
            and runtime.get("T_ego_from_lidar") == [0, 0, 0, 1, 0, 0, 0],
            "Expected Ego-frame PCD and identity T_ego_from_lidar in runtime.yaml")
    tolerance = integer(runtime.get("max_time_delta_ns", 0), "max_time_delta_ns")
    runtime["max_time_delta_ns"] = tolerance
    if args.device is not None:
        runtime["device_id"] = args.device
    if args.score_threshold is not None:
        runtime["score_threshold"] = args.score_threshold
    integer(runtime.get("device_id", 0), "device_id")
    threshold = runtime.get("score_threshold", 0.3)
    require(type(threshold) in (float, int) and math.isfinite(threshold) and 0 <= threshold <= 1,
            "score_threshold must be finite and in [0,1]")
    runtime.pop("diagnostic_directory", None)
    sizes = input_sizes(runtime, slots)

    samples = table(root, "sample")
    data = table(root, "sample_data")
    sensors = table(root, "sensor")
    calibrations = table(root, "calibrated_sensor")
    sensor_map = read_yaml(args.sensor_map) if args.sensor_map else {}
    require(isinstance(sensor_map, dict) and set(sensor_map) <= channels
            and all(isinstance(token, str) and token in sensors for token in sensor_map.values())
            and len(set(sensor_map.values())) == len(sensor_map),
            "Expected --sensor-map: physical channel -> distinct sensor token")
    require(samples, "No samples")
    ordered = sorted(samples.values(), key=lambda s: integer(s["frame_index"], "frame_index"))
    indices = [integer(s["frame_index"], "frame_index") for s in ordered]
    require(len(set(indices)) == len(indices), "Duplicate frame_index (expected one Recording)")
    require(len({s["recording_token"] for s in ordered if s.get("recording_token")}) <= 1,
            "Expected one Recording")
    if args.expected_frames is not None:
        require(len(ordered) == args.expected_frames, f"Expected {args.expected_frames} samples, got {len(ordered)}")
    end = len(ordered) if args.count is None else args.start + args.count
    require(args.start < end <= len(ordered), "Requested frame range exceeds sample count")
    ordered = ordered[args.start:end]
    grouped = {sample["token"]: [] for sample in ordered}
    for record in data.values():
        token = record.get("sample_token")
        require(token in samples, f"{record['token']}: unknown sample_token")
        if token in grouped:
            grouped[token].append(record)

    # Build a complete result in a sibling temporary directory. Never publish
    # a partially converted data set or overwrite the input/output directory.
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        (work / "points").mkdir()
        jobs, sensor_calibrations = [], {}
        channel_sensors = dict(sensor_map)
        sensor_channels = {sensor: channel for channel, sensor in sensor_map.items()}
        last_timestamp = -1
        for index, sample in enumerate(ordered, args.start):
            records = {}
            for record in grouped[sample["token"]]:
                sensor, calibration = resolve_record(record, sensors, calibrations)
                channel, path = source_file(root, directories, record, sensors[sensor],
                                            calibrations.get(calibration, {}), sensor_channels.get(sensor))
                require(channel not in records, f"Frame {index}: duplicate channel {channel}")
                require(channel_sensors.setdefault(channel, sensor) == sensor
                        and sensor_channels.setdefault(sensor, channel) == channel,
                        f"Frame {index}: sensor association changed for {channel}")
                if calibration:
                    require(sensor_calibrations.setdefault(sensor, calibration) == calibration,
                            f"Frame {index}: calibration changed for {channel}; use a separate runtime")
                records[channel] = (record, path)
            require(set(records) == channels, f"Frame {index}: missing channels {sorted(channels - set(records))}")

            lidar, pcd = records[LIDAR_CHANNEL]
            lidar_time = integer(lidar["timestamp_ns"], f"Frame {index} LiDAR timestamp_ns")
            stamp = integer(sample.get("timestamp_ns", lidar_time), f"Frame {index} timestamp_ns")
            require(stamp > last_timestamp, f"Frame {index}: non-increasing frame timestamp")
            last_timestamp = stamp
            require(abs(lidar_time - stamp) <= tolerance, f"Frame {index}: LiDAR timestamp out of tolerance")
            require(pcd.suffix.lower() == ".pcd", f"Expected PCD: {pcd}")
            images = []
            for slot, channel in slot_map.items():
                record, path = records[channel]
                time = integer(record["timestamp_ns"], f"Frame {index} {channel} timestamp_ns")
                require(abs(time - stamp) <= tolerance, f"Frame {index}: {channel} timestamp out of tolerance")
                require(path.suffix.lower() in (".jpg", ".jpeg", ".png"), f"Expected JPEG/PNG: {path}")
                with Image.open(path) as image:
                    require(image.format in ("JPEG", "PNG") and image.size == sizes[slot],
                            f"{path}: expected JPEG/PNG {sizes[slot]}, got {image.format} {image.size}")
                    image.verify()
                images.append({"id": slot, "file": str(path), "timestamp_ns": time})

            points = read_pcd(pcd)
            stem = f"{index:06d}"
            points_name, frame_name = f"points/{stem}.bin", f"{stem}.frame.yaml"
            points.tofile(work / points_name)
            frame = {"timestamp_ns": stamp, "lidar_timestamp_ns": lidar_time,
                     "points": points_name, "images": images}
            (work / frame_name).write_text(yaml.safe_dump(frame, sort_keys=False), encoding="utf-8")
            jobs.append({"id": str(stamp), "phase": "recording", "frame": frame_name,
                         "warmup": 0, "repeat": 1})
            print(f"Prepared {index + 1}/{end} {stamp}: {len(points)} points, {len(images)} cameras", flush=True)

        for name, selected in (("jobs.yaml", jobs), ("jobs_smoke.yaml", jobs[:20])):
            (work / name).write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
        (work / "runtime.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
        (work / "camera_slot_map.yaml").write_text(yaml.safe_dump(slot_map, sort_keys=False), encoding="utf-8")
        require(not output.exists() and not output.is_symlink(), f"Output already exists: {output}")
        work.rename(output)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(f"Prepared {len(jobs)} frames: {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", "--data-dir", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True,
                        help="Confirmed calibration/runtime YAML for this recording and camera slot map")
    parser.add_argument("--model-config", type=Path, help="Override runtime's V2 model manifest")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--slot-map", type=Path, help="YAML: model slot -> physical directory (default: BF1111)")
    parser.add_argument("--sensor-map", type=Path,
                        help="Optional YAML: physical channel -> sensor token for ambiguous file references")
    parser.add_argument("--start", type=int, default=0, help="Zero-based start in frame_index order")
    parser.add_argument("--count", type=int, help="Number of frames (default: all remaining)")
    parser.add_argument("--expected-frames", type=int, help="Optional check of total sample count")
    parser.add_argument("--device", type=int, help="Override runtime device_id")
    parser.add_argument("--score-threshold", type=float, help="Override runtime final detection threshold")
    args = parser.parse_args(argv)
    if args.start < 0 or args.count is not None and args.count < 1:
        parser.error("--start must be nonnegative and --count positive")
    if args.expected_frames is not None and args.expected_frames < 1:
        parser.error("--expected-frames must be positive")
    try:
        prepare(args)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
