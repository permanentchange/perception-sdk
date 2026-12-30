"""BEVFusion application sensor association; reads metadata, never converts assets."""
import math
from pathlib import Path

import yaml

from recording_data import integer, table, read_yaml, resolve_path, lidar_frames
from bevfusion_det.bevfusion_det_contract import validate_contract, validate_runtime_frames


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


def by_slot(entries, name, slots):
    require(isinstance(entries, list), f"{name}: expected list")
    result = {}
    for entry in entries:
        slot = entry["id"]
        require(slot in slots and slot not in result, f"{name}: unknown/duplicate slot {slot}")
        result[slot] = entry
    return result


def input_sizes(runtime, slots):
    """Validate actual source sizes; all geometric preprocessing belongs to SDK."""
    require(not runtime.get("disabled_camera_ids"), "Recording input requires all model cameras enabled")
    require("model_calibrations" not in runtime and "camera_undistortions" not in runtime, "Migrate legacy runtime.yaml")
    cameras = by_slot(runtime.get("cameras", []), "cameras", slots)
    require(set(cameras) == set(slots), "Provide all camera slots")
    sizes = {}
    for slot, entry in cameras.items():
        source=entry["source"]
        require(source["model"] in ("opencv_fisheye","pinhole"), f"{slot}: unsupported source model")
        width=integer(source["width"], name=f"{slot} source width")
        height=integer(source["height"], name=f"{slot} source height")
        require(width>0 and height>0 and isinstance(entry["preprocessing"],dict), f"{slot}: invalid source/preprocessing")
        sizes[slot]=(width,height)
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


def add_arguments(parser):
    parser.add_argument("--runtime", type=Path, required=True, help="Confirmed runtime/calibration YAML")
    parser.add_argument("--model-config", type=Path, help="Override runtime model manifest")
    parser.add_argument("--slot-map", type=Path, help="YAML: model camera slot -> Recording channel")
    parser.add_argument("--sensor-map", type=Path, help="YAML: channel -> sensor token when ambiguous")


def recording_inputs(root, runtime_path, model_config=None, slot_map=None, sensor_map=None):
    root = Path(root).expanduser().resolve(strict=True)
    runtime_path = Path(runtime_path).expanduser().resolve(strict=True)
    runtime = read_yaml(runtime_path)
    require(isinstance(runtime, dict), "runtime.yaml: expected mapping")
    runtime = dict(runtime)
    validate_runtime_frames(runtime)
    model = (Path(model_config).expanduser().resolve() if model_config else
             resolve_path(runtime_path.parent, runtime["model_config"]))
    slots = validate_contract(read_yaml(model), deployment=True)["model_spec"]["camera_slots"]
    mapping = read_yaml(slot_map) if slot_map else ({slot: slot for slot in slots}
                if set(slots) == set(DEFAULT_SLOT_MAP.values()) else dict(DEFAULT_SLOT_MAP))
    require(isinstance(mapping, dict) and set(mapping) == set(slots)
            and all(isinstance(v, str) and v and Path(v).name == v
                    and v not in (".", "..", LIDAR_CHANNEL) for v in mapping.values())
            and len(set(mapping.values())) == len(slots), "Expected one-to-one --slot-map")
    mapping = {slot: mapping[slot] for slot in slots}
    channels = set(mapping.values()) | {LIDAR_CHANNEL}
    directories = {channel: (root / "samples" / channel).resolve(strict=True) for channel in channels}
    require(all(p.is_dir() and root in p.parents for p in directories.values())
            and len(set(directories.values())) == len(directories), "Invalid sensor directories")
    runtime["model_config"] = str(model)
    runtime["max_time_delta_ns"] = integer(runtime.get("max_time_delta_ns", 0))
    integer(runtime.get("device_id", 0), name="device_id")
    threshold = runtime.get("score_threshold", .3)
    require(type(threshold) in (int, float) and math.isfinite(threshold) and 0 <= threshold <= 1,
            "Invalid runtime score_threshold")
    runtime.pop("diagnostic_directory", None)
    input_sizes(runtime, slots)
    samples, data = table(root, "sample"), table(root, "sample_data")
    sensors, calibrations = table(root, "sensor"), table(root, "calibrated_sensor")
    selected = read_yaml(sensor_map) if sensor_map else {}
    require(isinstance(selected, dict) and set(selected) <= channels
            and all(isinstance(v, str) and v in sensors for v in selected.values())
            and len(set(selected.values())) == len(selected), "Invalid --sensor-map")
    require(samples and len({s.get("recording_token") for s in samples.values()}) <= 1,
            "Expected one nonempty Recording")
    grouped = {token: [] for token in samples}
    for record in data.values():
        require(record.get("sample_token") in samples, "Unknown sample_token")
        grouped[record["sample_token"]].append(record)
    indexed = {row["sample_token"]: row for row in lidar_frames(root)}
    result, calibration_ids = [], {}
    channel_sensors = dict(selected)
    sensor_channels = {token: channel for channel, token in selected.items()}
    for sample_token, sample in samples.items():
        records = {}
        for record in grouped[sample_token]:
            sensor, calibration = resolve_record(record, sensors, calibrations)
            channel, path = source_file(root, directories, record, sensors[sensor],
                                       calibrations.get(calibration, {}), sensor_channels.get(sensor))
            require(channel not in records, f"Duplicate channel {channel}")
            require(channel_sensors.setdefault(channel, sensor) == sensor
                    and sensor_channels.setdefault(sensor, channel) == channel,
                    f"Sensor association changed for {channel}")
            if calibration:
                require(calibration_ids.setdefault(sensor, calibration) == calibration,
                        f"Calibration changed for {channel}; use a separate runtime")
            records[channel] = (record, path)
        require(set(records) == channels, f"Missing channels for sample {sample_token}")
        lidar, path = records[LIDAR_CHANNEL]
        require(sample_token in indexed and str(path) == indexed[sample_token]["points"],
                "Recording LiDAR identities differ")
        lidar_time = integer(lidar["timestamp_ns"])
        stamp = integer(sample.get("timestamp_ns", lidar_time))
        require(abs(lidar_time - stamp) <= runtime["max_time_delta_ns"], "LiDAR timestamp out of tolerance")
        images = []
        for slot, channel in mapping.items():
            record, image = records[channel]
            time = integer(record["timestamp_ns"])
            require(abs(time - stamp) <= runtime["max_time_delta_ns"], f"{channel}: timestamp out of tolerance")
            require(image.suffix.lower() in (".jpg", ".jpeg", ".png"), f"Unsupported image: {image}")
            images.append({"id": slot, "file": str(image), "timestamp_ns": time})
        result.append({**indexed[sample_token], "id": str(stamp), "timestamp_ns": stamp,
                       "lidar_timestamp_ns": lidar_time, "images": images,
                       "point_cloud_frame_id": runtime["point_cloud_frame_id"],
                       "frame_id": runtime["ego_frame_id"],
                       "T_ego_from_point_cloud": runtime["T_ego_from_point_cloud"]})
    result.sort(key=lambda row: row["timestamp_ns"])
    require(result and all(b["timestamp_ns"] > a["timestamp_ns"] for a, b in zip(result, result[1:])),
            "Expected distinct increasing frame timestamps")
    for index, frame in enumerate(result):
        frame["sequence_id"] = index
    return runtime, result


def write_jobs(output, frames):
    """Application file descriptors reference original PCD/images, without copies."""
    output = Path(output)
    directory = output / "frames"
    directory.mkdir()
    jobs = []
    for index, row in enumerate(frames):
        target = directory / f"{index:06d}.frame.yaml"
        data = {key: row[key] for key in ("timestamp_ns", "lidar_timestamp_ns", "sequence_id", "points", "images")}
        with target.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(data, stream, sort_keys=False)
        jobs.append({"id": row["id"], "frame": str(target), "phase": "recording", "warmup": 0, "repeat": 1})
    target = output / "jobs.yaml"
    with target.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(jobs, stream, sort_keys=False)
    return target
