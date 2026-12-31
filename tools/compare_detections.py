#!/usr/bin/env python3
"""Offline comparison of public CenterPoint results; not an accuracy metric."""
import json
import math
import sys
from collections import deque
from pathlib import Path


from cli_common import ArgumentParser, add_input, add_output


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def load_frames(path, timestamps=False):
    """Accept the SDK batch JSONL or legacy sequence_detections.jsonl schema."""
    frames = {}
    with Path(path).open(encoding="utf-8") as src:
        for line_no, line in enumerate(src, 1):
            try:
                record = json.loads(line, object_pairs_hook=unique_object)
                if "file" in record:
                    if record["status"] != "ok":
                        raise ValueError("SDK inference did not succeed")
                    name, objects, label = record["file"], record["objects"], "class_id"
                else:
                    name, objects, label = record["file_name"], record["detections"], "label"
                if not isinstance(name, str) or Path(name).name != name or not name.endswith(".pcd"):
                    raise ValueError("expected a PCD basename")
                if name in frames:
                    raise ValueError(f"duplicate frame {name}")
                if timestamps:
                    stamp = record["timestamp_ns"]
                    stem = Path(name).stem
                    if not stem.isascii() or not stem.isdecimal() or type(stamp) is not int or not 0 <= stamp < 2**63 or stamp != int(stem):
                        raise ValueError("timestamp_ns must equal the numeric filename stem")
                if not isinstance(objects, list):
                    raise ValueError("expected a detection array")
                detections = []
                for obj in objects:
                    cls = obj[label]
                    if type(cls) is not int or not -2**31 <= cls < 2**31:
                        raise ValueError("invalid public class ID")
                    box = tuple(map(number, obj["box"]))
                    score = number(obj["score"])
                    if len(box) != 7 or min(box[3:6]) <= 0 or not 0 <= score <= 1:
                        raise ValueError("invalid box or score")
                    detections.append((cls, box, score))
                frames[name] = detections
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not frames:
        raise ValueError(f"{path}: no frames")
    return frames


def corners(box):
    x, y, _, length, width, _, yaw = box
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x+c*u-s*v, y+s*u+c*v) for u, v in
            [(-length/2, -width/2), (length/2, -width/2),
             (length/2, width/2), (-length/2, width/2)]]


def cross(a, b, p):
    return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])


def bev_iou(a, b):
    # Clip a convex CCW rectangle by each edge of the other rectangle.
    polygon, clip = corners(a), corners(b)
    for i, start in enumerate(clip):
        end = clip[(i+1) % 4]
        if not polygon:
            return 0.0
        output = []
        prev = polygon[-1]
        dp = cross(start, end, prev)
        for cur in polygon:
            dc = cross(start, end, cur)
            if (dp >= 0) != (dc >= 0):
                t = dp/(dp-dc)
                output.append((prev[0]+t*(cur[0]-prev[0]), prev[1]+t*(cur[1]-prev[1])))
            if dc >= 0:
                output.append(cur)
            prev, dp = cur, dc
        polygon = output
    if len(polygon) < 3:
        return 0.0
    overlap = abs(sum(cross(polygon[0], polygon[i], polygon[i+1])
                      for i in range(1, len(polygon)-1)))/2
    aa, ab = a[3]*a[4], b[3]*b[4]
    overlap = min(overlap, aa, ab)
    return overlap/(aa+ab-overlap)


def match(left, right, min_iou, max_center):
    # Maximum-cardinality bipartite matching, not greedy detection-order matching.
    # Prefer higher IoU, then shorter center distance and original index among edges.
    edges = []
    for cls, a, _ in left:
        candidates = []
        for j, (other_cls, b, _) in enumerate(right):
            if cls != other_cls:
                continue
            distance = math.dist(a[:3], b[:3])
            if distance <= max_center:
                iou = bev_iou(a, b)
                if iou >= min_iou:
                    candidates.append((-iou, distance, j))
        edges.append([j for _, _, j in sorted(candidates)])
    owner, assigned = {}, {}
    for root in range(len(left)):
        queue, seen, parent = deque([root]), {root}, {}
        free = None
        while queue and free is None:
            i = queue.popleft()
            for j in edges[i]:
                if j in parent:
                    continue
                parent[j] = i
                if j not in owner:
                    free = j
                    break
                if owner[j] not in seen:
                    seen.add(owner[j])
                    queue.append(owner[j])
        while free is not None:
            i = parent[free]
            old = assigned.get(i)
            owner[free] = i
            assigned[i] = free
            free = old
    return sorted(assigned.items())


def compare(left, right, min_iou=0.5, max_center=0.5, expected_frames=None):
    if set(left) != set(right):
        raise ValueError(f"frame sets differ; reference-only={sorted(set(left)-set(right))[:10]}, candidate-only={sorted(set(right)-set(left))[:10]}")
    if expected_frames is not None and len(left) != expected_frames:
        raise ValueError(f"expected {expected_frames} frames, found {len(left)}")
    result = {"frames": len(left), "reference_objects": 0, "candidate_objects": 0,
              "matched": 0, "reference_only": 0, "candidate_only": 0,
              "min_bev_iou": None, "max_center_m": None, "max_abs_box_delta": None,
              "max_abs_score_delta": None, "different_frames": 0, "details": []}
    for name in sorted(left):
        a, b = left[name], right[name]
        pairs = match(a, b, min_iou, max_center)
        li, ri = {i for i, _ in pairs}, {j for _, j in pairs}
        lost = [i for i in range(len(a)) if i not in li]
        added = [j for j in range(len(b)) if j not in ri]
        result["reference_objects"] += len(a)
        result["candidate_objects"] += len(b)
        result["matched"] += len(pairs)
        result["reference_only"] += len(lost)
        result["candidate_only"] += len(added)
        result["different_frames"] += bool(lost or added)
        details = {"file": name, "matches": [], "reference_only_indices": lost,
                   "candidate_only_indices": added}
        for i, j in pairs:
            _, x, sx = a[i]
            _, y, sy = b[j]
            delta = [abs(u-v) for u, v in zip(x, y)]
            delta[6] = abs(math.remainder(x[6]-y[6], 2*math.pi))
            iou, center, score = bev_iou(x, y), math.dist(x[:3], y[:3]), abs(sx-sy)
            details["matches"].append({"reference_index": i, "candidate_index": j,
                                       "bev_iou": iou, "center_m": center,
                                       "abs_box_delta": delta, "abs_score_delta": score})
            if result["max_abs_box_delta"] is None:
                result.update(min_bev_iou=iou, max_center_m=center,
                              max_abs_box_delta=delta, max_abs_score_delta=score)
            else:
                result["min_bev_iou"] = min(result["min_bev_iou"], iou)
                result["max_center_m"] = max(result["max_center_m"], center)
                result["max_abs_box_delta"] = [max(u,v) for u,v in zip(result["max_abs_box_delta"], delta)]
                result["max_abs_score_delta"] = max(result["max_abs_score_delta"], score)
        result["details"].append(details)
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="Reference detection JSONL")
    add_input(parser, required=True, help="Candidate detection JSONL")
    add_output(parser, help="New JSON report file; default: stdout only")
    parser.add_argument("--min-iou", type=float, default=0.5, help="BEV IoU association gate")
    parser.add_argument("--max-center-m", type=float, default=0.5, help="3D center association gate")
    parser.add_argument("--timestamp-from-stem", action="store_true", help="require exact int64 ns timestamps matching filenames in both inputs")
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--require-all-matched", action="store_true", help="exit 1 on unmatched detections; not an accuracy acceptance test")
    args = parser.parse_args(argv)
    if not 0 < args.min_iou <= 1 or not math.isfinite(args.max_center_m) or args.max_center_m < 0 or (args.expected_frames is not None and args.expected_frames <= 0):
        parser.error("invalid association gates or expected frame count")
    try:
        result = compare(load_frames(args.reference, args.timestamp_from_stem),
                         load_frames(args.input, args.timestamp_from_stem),
                         args.min_iou, args.max_center_m, args.expected_frames)
        result.update(min_iou_gate=args.min_iou, max_center_gate_m=args.max_center_m,
                      timestamp_checked=args.timestamp_from_stem,
                      note="Association diagnostics only; assumes identical Ego/box semantics and mapped class IDs; velocity not compared; not ground truth.")
        serialized = json.dumps(result, indent=2, allow_nan=False)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(serialized + "\n")
        print(serialized)
    except (OSError, ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
        print(f"Comparison failed: {exc}", file=sys.stderr)
        return 2
    return int(args.require_all_matched and bool(result["reference_only"] or result["candidate_only"]))


if __name__ == "__main__":
    sys.exit(main())
