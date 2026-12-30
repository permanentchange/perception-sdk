#!/usr/bin/env python3
"""Verify installed BEVFusionDet consumers against a real DEB or install prefix.

Builds the standalone public-API examples OUTSIDE the SDK build tree and runs
real Xtreme1 frames with the supplied target-device TensorRT engine.
No mock fallback, no implicit downloads, no root privileges or apt changes.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
FRAME_LINE = re.compile(
    r"^frame=(\S+) timestamp_ns=(\d+) sequence_id=(\d+) detections=(\d+)$",
    re.MULTILINE,
)


def run(command, output, name, env=None, timeout=600):
    print("+", " ".join(map(str, command)), flush=True)
    completed = subprocess.run(
        [str(arg) for arg in command],
        env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=timeout, check=False,
    )
    (output / (name + ".log")).write_text(completed.stdout)
    if completed.returncode:
        tail = "\n".join(completed.stdout.splitlines()[-35:])
        raise RuntimeError(
            f"{name} failed ({completed.returncode}); "
            f"see {output / (name + '.log')}\n{tail}"
        )
    return completed.stdout


def installed_package_directory(work, args):
    if args.deb:
        stage = work / "extracted-deb"
        stage.mkdir()
        run(["dpkg-deb", "-x", args.deb.resolve(), stage], work, "extract")
        return stage
    return args.prefix.resolve()


def package_config(prefix):
    configs = sorted(prefix.rglob("PerceptionConfig.cmake"))
    if len(configs) != 1:
        raise RuntimeError(
            f"Expected exactly one installed PerceptionConfig.cmake under {prefix}: {configs}"
        )
    config_dir = configs[0].parent
    libdir = config_dir.parent.parent
    if not list(libdir.glob("libperception.so*")):
        raise RuntimeError(f"No installed libperception.so under {libdir}")
    if not (config_dir / "PerceptionTargets.cmake").is_file():
        raise RuntimeError("Installed CMake exported target is missing")
    return config_dir, libdir


def assertions(output, ids, cycles, expected):
    rows = [(name, int(stamp), int(seq), int(count))
            for name, stamp, seq, count in FRAME_LINE.findall(output)]
    if len(rows) != len(ids) * cycles:
        raise RuntimeError(
            f"Expected {len(ids) * cycles} successful Infer records, found {len(rows)}"
        )
    if [row[0] for row in rows] != ids * cycles:
        raise RuntimeError("Frame ordering/IDs differ from prepared jobs")
    if [row[2] for row in rows] != list(range(len(rows))):
        raise RuntimeError("Sequence ID was not propagated across streaming calls")
    if expected is not None:
        for index, row in enumerate(rows):
            if row[3] != expected[index % len(ids)]:
                raise RuntimeError(
                    f"Unexpected detections for {row[0]}: {row[3]}, "
                    f"expected {expected[index % len(ids)]}"
                )
    return [{"id": row[0], "timestamp_ns": row[1],
             "sequence_id": row[2], "detections": row[3]} for row in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    installed = p.add_mutually_exclusive_group(required=True)
    installed.add_argument("--deb", type=Path, help="Real target-architecture SDK .deb")
    installed.add_argument("--prefix", type=Path, help="Existing real SDK install prefix")
    p.add_argument("--prepared-dir", type=Path, required=True,
                   help="Saved BEVFusion benchmark directory with runtime.yaml/jobs.yaml; no conversion required")
    p.add_argument("--model-config", type=Path, required=True,
                   help="Real Orin/x86_64 model.yaml with compatible engines")
    p.add_argument("--expected-counts",
                   help="Optional comma-separated counts for jobs in manifest order, e.g. 6,1")
    p.add_argument("--work-dir", type=Path,
                   help="New directory for unpacked package, build trees and evidence")
    args = p.parse_args()

    prepared = args.prepared_dir.resolve(strict=True)
    model = args.model_config.resolve(strict=True)
    config_file, jobs_file = prepared / "runtime.yaml", prepared / "jobs.yaml"
    if not config_file.is_file() or not jobs_file.is_file():
        p.error("Prepared runtime.yaml and jobs.yaml are required")
    jobs = yaml.safe_load(jobs_file.read_text())
    if not isinstance(jobs, list) or not jobs:
        p.error("Expected nonempty prepared jobs.yaml")
    ids = [str(job["id"]) for job in jobs]
    if len(ids) != len(set(ids)):
        p.error("Duplicate prepared job IDs")
    expected = None
    if args.expected_counts:
        try:
            expected = [int(x) for x in args.expected_counts.split(",")]
        except ValueError:
            p.error("Invalid --expected-counts; expected comma-separated integers")
        if len(expected) != len(ids) or any(x < 0 for x in expected):
            p.error("Expected one nonnegative detection count per job")

    with ExitStack() as stack:
        if args.work_dir:
            work = args.work_dir.resolve()
            work.mkdir(parents=True, exist_ok=False)
        else:
            work = Path(stack.enter_context(
                tempfile.TemporaryDirectory(prefix="perception-installed-consumer-")))
        prefix = installed_package_directory(work, args)
        config_dir, libdir = package_config(prefix)

        environment = os.environ.copy()
        environment.pop("LD_PRELOAD", None)
        previous = environment.get("LD_LIBRARY_PATH", "")
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(libdir), str(libdir / "perception-sdk")] +
            ([previous] if previous else []))

        runtime = yaml.safe_load(config_file.read_text())
        runtime["model_config"] = str(model)
        runtime["score_threshold"] = 0.3
        runtime.pop("diagnostic_directory", None)
        runtime_file = work / "test-runtime.yaml"
        runtime_file.write_text(yaml.safe_dump(runtime, sort_keys=False))

        # Copy only example sources into the isolated workspace. The consumer
        # builds must not be able to include SDK source-tree/private headers.
        external_sources = work / "consumer-sources"
        external_sources.mkdir()
        for part in ("bevfusion_det_support", "minimal_bevfusion_det",
                     "streaming_bevfusion_det"):
            shutil.copytree(ROOT / "examples" / part, external_sources / part)

        shutil.copy2(ROOT / "examples/pcd_reader.hpp", external_sources / "pcd_reader.hpp")

        executables = {}
        for name in ("minimal_bevfusion_det", "streaming_bevfusion_det"):
            source = external_sources / name
            build = work / ("build-" + name)
            run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                 "-DPerception_DIR=" + str(config_dir)],
                work, "configure-" + name, environment)
            run(["cmake", "--build", build, "--parallel", "2"],
                work, "build-" + name, environment)
            executable = build / name
            library_map = run(["ldd", executable], work, "ldd-" + name, environment)
            if "not found" in library_map:
                raise RuntimeError("Unresolved library in installed consumer: " + name)
            bindings = [line for line in library_map.splitlines()
                        if "libperception.so" in line and "=>" in line]
            if len(bindings) != 1:
                raise RuntimeError("Expected exactly one installed SDK library: " + name)
            loaded = Path(bindings[0].split("=>", 1)[1].split("(", 1)[0].strip())
            if not loaded.resolve().is_relative_to(libdir.resolve()):
                raise RuntimeError(f"SDK loaded outside tested package: {loaded}")
            executables[name] = executable

        frame = (prepared / jobs[0]["frame"]).resolve(strict=True)
        single = run([executables["minimal_bevfusion_det"], runtime_file, frame],
                     work, "infer-minimal", environment)
        minimal_rows = assertions(single, ids[:1], 1,
                                  expected[:1] if expected is not None else None)

        stream = run([executables["streaming_bevfusion_det"],
                      runtime_file, jobs_file, "--cycles", "2"],
                     work, "infer-streaming", environment)
        streaming_rows = assertions(stream, ids, 2, expected)
        if "stream_summary succeeded=" + str(2 * len(ids)) not in stream:
            # Stream summary is written to stderr and captured with stdout.
            raise RuntimeError("Streaming summary did not confirm every frame")
        if "dropped=0 recreated=0" not in stream:
            raise RuntimeError("Streaming run unexpectedly dropped/recreated frames")

        report = {"package": str(args.deb or args.prefix),
                  "config_dir": str(config_dir), "libdir": str(libdir),
                  "model_config": str(model),
                  "minimal": minimal_rows, "streaming": streaming_rows}
        (work / "verification.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print("PASS: installed BEVFusionDet consumer configure/link/ldd/"
              "real single-frame and two-cycle streaming inference")
        print("Evidence:", work / "verification.json")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired,
            yaml.YAMLError) as error:
        raise SystemExit(f"Installed consumer verification failed: {error}")
