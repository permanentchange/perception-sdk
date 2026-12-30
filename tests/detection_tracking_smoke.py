#!/usr/bin/env python3
"""Run a real C++ detector/tracker consumer; assets and output stay outside Git."""
import argparse
import ctypes
import ctypes.util
import json
import math
import subprocess
import tempfile
from pathlib import Path


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite output")
    if isinstance(value, dict):
        for child in value.values():
            finite(child)
    if isinstance(value, list):
        for child in value:
            finite(child)


def validate(path, require_nonempty):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or records[0]["record_type"] != "metadata":
        raise ValueError("Missing class/pose metadata")
    metadata = records[0]
    supported = set(metadata["supported_class_ids"])
    previous, nonempty, history, frames = {}, 0, False, []
    for record in records[1:]:
        if record["record_type"] != "frame":
            raise ValueError(f"Unexpected error record: {record}")
        finite(record)
        if len(record["detections"]) != record["detection_count"] or len(record["tracks"]) != record["track_count"]:
            raise ValueError("Output count mismatch")
        ids = {track["track_id"] for track in record["tracks"]}
        if len(ids) != len(record["tracks"]) or any(i <= 0 for i in ids):
            raise ValueError("Invalid/duplicate Track ID")
        if any(track["class_id"] not in supported for track in record["tracks"]):
            raise ValueError("Unsupported tracked class")
        sequence = record["sequence"]
        old = previous.get(sequence)
        if old:
            if record["timestamp_ns"] <= old["timestamp_ns"]:
                raise ValueError("Non-increasing result time")
            history |= old["track_count"] > 0 and any(d["class_id"] in supported for d in record["detections"])
            continued = sorted(ids & {t["track_id"] for t in old["tracks"]})
        else:
            continued = []
        if record["ego_pose"]["timestamp_ns"] != record["timestamp_ns"]:
            raise ValueError("Pose/result timestamp mismatch")
        nonempty += record["track_count"] > 0
        print(f"{sequence}/{record['id']}: detections={record['detection_count']} tracks={record['track_count']} IDs={sorted(ids)} continued={continued}")
        previous[sequence] = record
        frames.append(record)
    if len(frames) < 2:
        raise ValueError("Need at least two real frames")
    if require_nonempty and (nonempty < 2 or not history):
        raise ValueError("Nonempty first/history tracking NOT verified; data limitation")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if not args.config:
        print("SKIP: no external detection/tracking smoke config");return 77
    job = json.loads(Path(args.config).read_text())
    for key in ("detector_config", "tracker_config", "sequence"):
        if not Path(job[key]).is_file():
            raise ValueError(f"Explicit smoke asset missing: {job[key]}")
    # Presence only; inference is performed exclusively by the C++ public APIs.
    cuda = ctypes.CDLL(ctypes.util.find_library("cudart") or "libcudart.so.12")
    count = ctypes.c_int()
    status = cuda.cudaGetDeviceCount(ctypes.byref(count))
    if status in (35, 100) or (status == 0 and count.value == 0):
        print("SKIP: no CUDA GPU/driver");return 77
    if status != 0:
        raise RuntimeError(f"cudaGetDeviceCount failed: {status}")
    directory = Path(tempfile.mkdtemp(prefix="tracking-smoke-", dir=args.executable.resolve().parent))
    output = directory / "tracks.jsonl"
    command = [str(args.executable.resolve()), "--batch", job["detector_config"], job["tracker_config"], job["sequence"], str(output), *job.get("options", [])]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (directory / "run.log").write_text(result.stdout)
    if result.returncode:
        raise RuntimeError(f"C++ consumer failed ({result.returncode}): {result.stdout}")
    validate(output, job.get("require_nonempty", True))
    print(f"PASS true sensor Infer -> public Tracker Update; output={output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"FAIL: {error}")
        raise SystemExit(1)
