"""Offline frame/pose adapters shared by tracking applications, not SDK code."""
import json
import math
import os
from pathlib import Path

import yaml


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Non-finite JSON value: {value}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique_keys, parse_constant=reject_constant)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line, object_pairs_hook=unique_keys, parse_constant=reject_constant)
                for line in stream if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_path(base, value):
    # Preserve the YAML owner's lexical directory when resolving relative assets.
    return Path(os.path.abspath(Path(base) / Path(value).expanduser()))


def integer(value, low=0, high=2**63 - 1, name="timestamp_ns"):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def class_table(entries):
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty object_classes table")
    result = {}
    for entry in entries:
        key = integer(entry["id"], -(2**31), 2**31 - 1, "class ID")
        name = entry["name"]
        if not isinstance(name, str) or not name or key in result or name in result.values():
            raise ValueError("Invalid/duplicate class ID or name")
        result[key] = name
    return result


def vector(value, size, name):
    if (not isinstance(value, list) or len(value) != size
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError(f"Expected {size} finite numbers: {name}")
    return value


def planar_pose(pose, stamp, reference):
    translation = vector(pose["translation"], 3, "translation")
    q = vector(pose["rotation"], 4, "rotation wxyz")
    norm = math.hypot(*q)
    if abs(norm - 1) > 1e-6:
        raise ValueError("Ego quaternion must be unit wxyz")
    w, x, y, z = [value / norm for value in q]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return {"timestamp_ns": stamp, "reference_frame_id": reference,
            "translation": list(translation), "rotation": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]}


def table(root, name):
    rows = read_json(root / (name + ".json"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected {name}.json array")
    result = {}
    for row in rows:
        token = row["token"]
        if not isinstance(token, str) or not token or token in result:
            raise ValueError(f"Invalid/duplicate {name} token")
        result[token] = row
    return result


def recording_frames(root, ego="ego"):
    """Read one local ns Recording; never infer poses or reset across gaps."""
    root = Path(root).expanduser().resolve()
    samples, poses = table(root, "sample"), table(root, "ego_pose")
    records = table(root, "sample_data")
    frames, sample_tokens, seen_paths = [], set(), set()
    identity = None
    for record in records.values():
        if record.get("valid") is False or Path(record["filename"]).suffix.lower() != ".pcd":
            continue
        sample = samples[record["sample_token"]]
        pose = poses[record["ego_pose_token"]]
        recording = sample.get("recording_token")
        if not isinstance(recording, str) or not recording or pose.get("recording_token") != recording:
            raise ValueError("LiDAR sample and EgoPose must identify the same Recording")
        segment = integer(pose["pose_segment"], name="pose_segment")
        current = (recording, segment)
        if identity is not None and current != identity:
            raise ValueError("Recording/pose_segment changed; run each reference sequence separately")
        identity = current
        stamp = integer(record["timestamp_ns"])
        if integer(pose["timestamp_ns"]) != stamp:
            raise ValueError("EgoPose and LiDAR timestamps differ; interpolation is not implemented")
        path = resolve_path(root, record["filename"])
        if not path.is_file():
            raise FileNotFoundError(path)
        if path in seen_paths or sample["token"] in sample_tokens:
            raise ValueError("Duplicate LiDAR path/sample; select one LiDAR source")
        seen_paths.add(path)
        sample_tokens.add(sample["token"])
        reference = f"recording_{recording}_pose_{segment}"
        if reference == ego:
            raise ValueError("Reference and Ego frame IDs must differ")
        frames.append({"record_type": "frame", "sequence": reference, "id": str(stamp),
                       "timestamp_ns": stamp, "sequence_id": 0, "frame_id": ego,
                       "ego_pose": planar_pose(pose, stamp, reference),
                       "original_ego_pose": pose, "pose_source": "ego_pose.json:planar",
                       "sample_token": sample["token"], "points": str(path), "point_format": "pcd",
                       "T_ego_from_point_cloud": [0, 0, 0, 1, 0, 0, 0]})
    frames.sort(key=lambda row: row["timestamp_ns"])
    if not frames or any(b["timestamp_ns"] <= a["timestamp_ns"] for a, b in zip(frames, frames[1:])):
        raise ValueError("Expected nonempty LiDAR sequence with distinct capture timestamps")
    for index, frame in enumerate(frames):
        frame["sequence_id"] = index
    return frames


def frame_index(frames):
    index = {}
    for frame in frames:
        for alias in (frame["points"], str(Path(frame["points"]).resolve()),
                      str(frame["timestamp_ns"]), frame["sample_token"]):
            if alias in index and index[alias] is not frame:
                raise ValueError(f"Ambiguous capture frame identifier: {alias}")
            index[alias] = frame
    return index


def detection_frames(directory, captures, config):
    """Read the shared detector measurement format, without algorithm dispatch."""
    rows = read_jsonl(Path(directory) / "measurements.jsonl")
    if not rows or rows[0].get("record_type") != "metadata":
        raise ValueError("Missing detector benchmark metadata")
    index, result, seen = frame_index(captures), [], set()
    classes = class_table(config["object_classes"])
    for row in rows[1:]:
        if row.get("record_type") != "measurement":
            raise ValueError("Expected successful detector measurements only")
        key = row["frame"]
        if key not in index:
            raise ValueError(f"No unique capture metadata for measured frame: {key}")
        capture = index[key]
        if capture["id"] in seen:
            continue
        seen.add(capture["id"])
        detections = row["detections"]
        if not isinstance(detections, list) or row["detection_count"] != len(detections):
            raise ValueError("Detector result count mismatch")
        for detection in detections:
            if integer(detection["class_id"], -(2**31), 2**31 - 1, "class ID") not in classes:
                raise ValueError(f"Undeclared input class: {detection['class_id']}")
            validate_object(detection)
        result.append({**capture, "source_frame": key, "detections": detections})
    result.sort(key=lambda row: row["timestamp_ns"])
    if not result:
        raise ValueError("No saved detector frames")
    return result


def validate_object(item):
    box = vector(item["box"], 7, "box")
    if any(value <= 0 for value in box[3:6]) or not -math.pi - 1e-6 <= box[6] < math.pi + 1e-6:
        raise ValueError("Invalid dimensions or yaw")
    score = item["score"]
    if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid object score")
    if item.get("velocity") is not None:
        vector(item["velocity"], 2, "velocity")


def prepared_frames(directory, captures):
    """Associate prepared sensor frames to captures using explicit timestamps."""
    directory = Path(directory).expanduser().resolve()
    index = {frame["timestamp_ns"]: frame for frame in captures}
    jobs = read_yaml(directory / "jobs.yaml")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Expected nonempty prepared jobs.yaml")
    result, seen, ids = [], set(), set()
    for job in jobs:
        path = resolve_path(directory, job["frame"])
        frame = read_yaml(path)
        stamp = integer(frame["timestamp_ns"])
        if stamp not in index or stamp in seen or str(job["id"]) in ids:
            raise ValueError("Missing/duplicate prepared frame capture identity")
        seen.add(stamp)
        ids.add(str(job["id"]))
        result.append({**index[stamp], "id": str(job["id"]), "prepared_frame": str(path)})
    result.sort(key=lambda row: row["timestamp_ns"])
    return result


def validate_continuous(frames, ego):
    previous, reference, sequence, ids = -1, None, None, set()
    for row in frames:
        stamp = integer(row["timestamp_ns"])
        integer(row["sequence_id"], 0, 2**64 - 1, "sequence_id")
        pose = row["ego_pose"]
        ref = pose["reference_frame_id"]
        if (not isinstance(row["id"], str) or not row["id"] or row["id"] in ids
                or stamp <= previous or row["frame_id"] != ego
                or not isinstance(ref, str) or not ref or ref == ego
                or integer(pose["timestamp_ns"]) != stamp
                or (reference is not None and ref != reference)
                or not isinstance(row["sequence"], str) or not row["sequence"]
                or (sequence is not None and sequence != row["sequence"])):
            raise ValueError("Expected one continuous, distinct, increasing Ego/reference sequence")
        planar_pose(pose, stamp, ref)  # Validate the supplied finite unit pose.
        ids.add(row["id"])
        previous, reference, sequence = stamp, ref, row["sequence"]
    if not frames:
        raise ValueError("Empty tracking sequence")


def select_prefix(frames, iterations):
    if iterations is None:
        return frames
    if iterations < 1 or iterations > len(frames):
        raise ValueError(f"--iterations must be in [1, {len(frames)}]; tracking never cycles inputs")
    return frames[:iterations]
