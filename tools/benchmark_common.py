"""Shared benchmark CLI/report helpers; no inference or tensor-dump dependency."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile

REPO = Path(__file__).resolve().parents[1]


def count(value):
    n = int(value)
    if not 0 <= n <= 1_000_000:
        raise argparse.ArgumentTypeError("expected an integer in [0, 1000000]")
    return n


def add_arguments(parser, algorithm):
    parser.add_argument("--warmup", type=count, default=10, help="Total warmup calls (default: 10)")
    parser.add_argument("--iterations", type=count, default=None, help="Measured calls: sequence defaults to all frames, single to 100")
    parser.add_argument("--mode", choices=("single", "sequence"), default=None,
                        help="single repeats the first frame; sequence visits each selected frame once")
    parser.add_argument("--profile", action="store_true", help="Enable CPU/CUDA Event stage timing")
    parser.add_argument("--output-dir", type=Path, default=Path(f"test_outputs/{algorithm}/benchmark"),
                        help="Parent for a new unique run directory; defaults under current working directory")
    binary = "centerpoint_voxel_demo" if algorithm == "centerpoint_voxel" else "bevfusion_det_demo"
    parser.add_argument("--demo", type=Path, default=REPO / "build/release" / binary)
    parser.add_argument("--keep-library-env", action="store_true", help="Keep LD_LIBRARY_PATH/LD_PRELOAD")


def prepare_run(args, parser):
    if args.iterations == 0:
        parser.error("--iterations must be positive")
    args.demo = args.demo.resolve()
    if not args.demo.is_file() or not os.access(args.demo, os.X_OK):
        parser.error(f"Demo executable not found: {args.demo}; build the real backend first")
    parent = args.output_dir.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ-")
    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))


def stats(values):
    """Population std; percentiles use linear interpolation at (N-1)*p."""
    xs = sorted(values)
    if not xs or any(not math.isfinite(x) or x < 0 for x in xs):
        raise ValueError("Expected nonempty finite nonnegative measurements")

    def percentile(p):
        at = (len(xs) - 1) * p
        lo, hi = math.floor(at), math.ceil(at)
        return xs[lo] + (xs[hi] - xs[lo]) * (at - lo)

    return {"count": len(xs), "mean": statistics.fmean(xs), "std": statistics.pstdev(xs),
            "min": xs[0], "max": xs[-1], "p50": percentile(.50),
            "p95": percentile(.95), "p99": percentile(.99)}


def collect_environment():
    gpu_environment = {}
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,pci.bus_id,driver_version,pstate,temperature.gpu,power.draw",
                                 "--format=csv,noheader"], capture_output=True, text=True, timeout=10, check=True)
        gpu_environment["nvidia_smi_after_run"] = result.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError) as exc:
        gpu_environment["nvidia_smi_error"] = str(exc)
    return {"platform": platform.platform(), "python": platform.python_version(),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), **gpu_environment}


def write_report(output, args, command, metadata, rows):
    if len(rows) != args.iterations or any(r["record_type"] != "measurement" for r in rows):
        raise ValueError("Incomplete benchmark output")
    stage_names = sorted({s["timer"] + "." + s["name"] for r in rows for s in r["stages"]})
    if not args.profile and stage_names:
        raise ValueError("Unexpected stages in unprofiled output")
    if args.profile and not stage_names:
        raise ValueError("Missing profiling stages")
    times = {"initialization_wall": stats([metadata["initialization_ms"]]),
             "infer_wall": stats([r["infer_ms"] for r in rows])}
    if args.profile:
        times["profile_wall"] = stats([r["profile_wall_ms"] for r in rows])
    for name in stage_names:
        times[name] = stats([s["elapsed_ms"] for r in rows for s in r["stages"]
                             if s["timer"] + "." + s["name"] == name])
    total_ms = sum(r["infer_ms"] for r in rows)
    if total_ms <= 0:
        raise ValueError("Invalid total inference time")
    report = {
        "schema_version": 1, "metadata": metadata,
        "options": json.loads(json.dumps(vars(args), default=str)),
        "command": command, "environment": collect_environment(),
        "frames": list(dict.fromkeys(r["frame"] for r in rows)),
        "timings_ms": times, "fps": len(rows) * 1000 / total_ms,
        "input_points": stats([r["input_points"] for r in rows]),
        "detection_count": stats([r["detection_count"] for r in rows]),
        "notes": ["Warmup, input reads/decoding, pre-uploaded device inputs, report writing and visualization are excluded.",
                  "CPU intervals include host submission/wait where named. CPU and GPU intervals can overlap; do not sum them.",
                  "CUDA Event intervals measure stream elapsed time, including possible scheduling/host-submission gaps; not kernel-only time.",
                  "FPS = 1000 / mean Infer wall ms for serial calls; initialization is one Create call, excluding config parsing.",
                  "Std is population std; percentiles use linear interpolation at (count-1)*p; absent stages are not zero-filled."]}
    fields = ["iteration", "frame", "input_points", "detection_count", "infer_ms"]
    if args.profile:
        fields += ["profile_wall_ms"]
    fields += [name + "_ms" for name in stage_names]
    with (output / "measurements.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {k: row[k] for k in fields if k in row}
            flat.update({s["timer"] + "." + s["name"] + "_ms": s["elapsed_ms"] for s in row["stages"]})
            writer.writerow(flat)
    pending = output / "report.partial.json"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pending.rename(output / "report.json")
    print(f"{metadata['algorithm']} | init {metadata['initialization_ms']:.3f} ms | "
          f"{len(rows)} calls | {report['fps']:.2f} FPS | GPU {metadata['gpu'].get('name', 'unknown')}")
    print(f"{'Timer / stage (ms)':48} {'Count':>7} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'P50':>10} {'P95':>10} {'P99':>10}")
    for name, metric in times.items():
        print(f"{name:48} {metric['count']:7d}" + "".join(f" {metric[k]:10.4f}" for k in ("mean", "std", "min", "max", "p50", "p95", "p99")))
    print(f"Points: {int(report['input_points']['min'])}..{int(report['input_points']['max'])}; "
          f"detections: {int(report['detection_count']['min'])}..{int(report['detection_count']['max'])}")
    print(f"Report: {output / 'report.json'}\nCSV:    {output / 'measurements.csv'}")
    return report


def execute(args, output, command, report_writer=write_report):
    env = os.environ.copy()
    if not args.keep_library_env:
        env.pop("LD_LIBRARY_PATH", None)
        env.pop("LD_PRELOAD", None)
    print(f"Output: {output}", flush=True)
    with (output / "runtime.log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if completed.returncode:
        tail = "\n".join((output / "runtime.log").read_text(errors="replace").splitlines()[-20:])
        raise RuntimeError(f"Benchmark failed ({completed.returncode}); see {output / 'runtime.log'}\n{tail}")
    records = [json.loads(line) for line in (output / "measurements.jsonl").read_text().splitlines()]
    if not records or records[0].get("record_type") != "metadata":
        raise ValueError("Missing benchmark metadata")
    return report_writer(output, args, command, records[0], records[1:])
