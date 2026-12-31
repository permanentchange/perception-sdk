"""File metadata and input manifests shared by offline applications; no SDK code."""
import json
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


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    return unique_keys((loader.construct_object(key, deep=deep), loader.construct_object(value, deep=deep))
                       for key, value in node.value)


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.load(stream, Loader=UniqueLoader)


def resolve_path(base, value):
    # Preserve the YAML owner's lexical directory when resolving relative assets.
    return Path(os.path.abspath(Path(base) / Path(value).expanduser()))


def integer(value, low=0, high=2**63 - 1, name="timestamp_ns"):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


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


def lidar_frames(root):
    """Index local nanosecond Recording PCDs without requiring localization."""
    root = Path(root).expanduser().resolve(strict=True)
    rows = read_json(root / "sample_data.json")
    if not isinstance(rows, list):
        raise ValueError("sample_data.json must be an array")
    result, seen, samples = [], set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("sample_data.json: expected object")
        if row.get("valid") is False or row.get("is_valid") is False:
            continue
        name = row.get("filename")
        if not isinstance(name, str) or not name:
            raise ValueError("sample_data.json: missing filename")
        if Path(name).suffix.lower() != ".pcd":
            continue
        path = resolve_path(root, name)
        if not path.is_file():
            # Some exports name files relative to samples/ or its LIDAR directory.
            candidates = {resolve_path(root / "samples", name),
                          resolve_path(root / "samples/LIDAR", name)}
            found = {candidate for candidate in candidates if candidate.is_file()}
            if len(found) != 1:
                raise ValueError(f"Missing/ambiguous LiDAR reference: {name}")
            path = found.pop()
        stamp = integer(row["timestamp_ns"])
        sample = row.get("sample_token")
        if path.resolve() in seen or sample is not None and sample in samples:
            raise ValueError("Duplicate LiDAR path/sample; select one LiDAR source")
        seen.add(path.resolve())
        if sample is not None:
            samples.add(sample)
        result.append({"id": str(stamp), "timestamp_ns": stamp, "lidar_timestamp_ns": stamp,
                       "points": str(path), "point_format": "pcd", "sample_token": sample})
    result.sort(key=lambda row: row["timestamp_ns"])
    if not result or any(b["timestamp_ns"] <= a["timestamp_ns"] for a, b in zip(result, result[1:])):
        raise ValueError("Expected nonempty LiDAR sequence with distinct capture timestamps")
    for index, frame in enumerate(result):
        frame["sequence_id"] = index
    return result


def write_inputs(output, frames):
    """Snapshot paths and capture metadata, never sensor bytes."""
    with (Path(output) / "inputs.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(frames, stream, sort_keys=False)


def select_detection_frames(args, frames):
    queries = getattr(args, "frame", None)
    if queries:
        selected = set()
        for query in queries:
            matches = [row for row in frames if str(row["id"]) == query]
            if not matches:
                matches = [row for row in frames if query in (Path(row["points"]).name, Path(row["points"]).stem)]
            if len(matches) != 1:
                raise ValueError(f"--frame must match exactly one input: {query} ({len(matches)} matches)")
            selected.add(str(matches[0]["id"]))
        frames = [row for row in frames if str(row["id"]) in selected]
    if args.mode is None:
        args.mode = "sequence" if getattr(args, "nus_root", None) is not None else "single"
    if args.mode == "single":
        frames = frames[:1]
        args.iterations = 100 if args.iterations is None else args.iterations
    else:
        args.iterations = len(frames) if args.iterations is None else args.iterations
        if not 1 <= args.iterations <= len(frames):
            raise ValueError(f"--iterations must be in [1, {len(frames)}]; sequence never cycles")
        frames = frames[:args.iterations]
    if not frames or not 1 <= args.iterations <= 1_000_000:
        raise ValueError("Expected nonempty inputs and positive --iterations <= 1000000")
    return frames
