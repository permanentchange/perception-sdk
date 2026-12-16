#!/usr/bin/env python3
"""Build one BEVFusionDet precision with target-device trtexec; no publication gate."""
import argparse
from pathlib import Path
import sys
import shutil
import subprocess

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import source_check, provenance


def build(source, output, precision, trtexec, workspace_mib, optimization_level, device):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError("Choose an output directory outside the export")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    export, _, _, _ = source_check(source)
    graphs = {}
    onnx = {}
    for name in ("camera", "bev_features", "query_decoder", "lidar_sparse"):
        graph = export["graphs"][name]
        sparse = name == "lidar_sparse"
        if graph["format"] != ("libspconv" if sparse else "onnx"):
            raise ValueError(f"Unexpected graph format: {name}")
        onnx[name] = (source / graph["file"]).resolve(strict=True)
        if not onnx[name].is_file():
            raise ValueError(f"Expected ONNX file: {onnx[name]}")
        item = dict(file=f"assets/{name}.onnx" if sparse else f"assets/{name}.engine",
                    format="libspconv" if sparse else "tensorrt")
        if not sparse:
            for role in ("inputs", "outputs"):
                item[role] = {key: dict(dtype=spec["dtype"], shape=spec["shape"])
                              for key, spec in graph[role].items()}
        graphs[name] = item
    decoder = next(stage for stage in export["execution_plan"] if stage["id"] == "query_decoder")
    connections = {}
    for target, value in decoder["inputs"].items():
        if target == "query_ids":
            continue
        if not value.startswith("bev_features."):
            raise ValueError(f"Unsupported query connection: {target}")
        connections[target] = value[len("bev_features."):]
    model = dict(kind="bevfusion_det", deployment_format_version=2, graphs=graphs, model_spec={k:v for k,v in export["model_spec"].items() if k not in ("crop_keep","norm_mean","norm_std")}, source_provenance=provenance(source),
                 query_inputs=connections, cameras={"slots": export["cameras"]["slots"]},
                 classes=[dict(id=c["id"], name=c["name"]) for c in export["classes"]])
    executable = shutil.which(str(trtexec))
    if executable is None:
        raise ValueError(f"trtexec not executable: {trtexec}")
    if precision not in ("fp32", "fp16") or workspace_mib < 1 or not 0 <= optimization_level <= 5 or device < 0:
        raise ValueError("Invalid build settings")
    output.mkdir(parents=True, exist_ok=False)
    (output / "assets").mkdir()
    for name in ("camera", "bev_features", "query_decoder"):
        engine = output / graphs[name]["file"]
        log = output / f"{name}.build.log"
        command = [executable, f"--onnx={onnx[name]}", f"--saveEngine={engine}",
                   "--noTF32", f"--memPoolSize=workspace:{workspace_mib}",
                   f"--builderOptimizationLevel={optimization_level}", f"--device={device}",
                   "--skipInference"]
        if precision == "fp16":
            command.append("--fp16")
        print(f"Building {name} ({precision}); log: {log}", flush=True)
        with log.open("w") as stream:
            status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
        if status or not engine.is_file() or engine.stat().st_size == 0:
            raise RuntimeError(f"Engine build failed for {name}; see {log}")
    shutil.copyfile(onnx["lidar_sparse"], output / graphs["lidar_sparse"]["file"])
    with (output / "model.yaml").open("x") as stream:
        yaml.safe_dump(model, stream, sort_keys=False, allow_unicode=True)
    return output / "model.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32",
                        help="FP32 (no TF32) or TensorRT mixed precision FP16, retaining original graph IO")
    parser.add_argument("--trtexec", default=shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec")
    parser.add_argument("--workspace-mib", type=int, default=2048)
    parser.add_argument("--optimization-level", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    try:
        print(build(args.source, args.output_dir, args.precision, args.trtexec,
                    args.workspace_mib, args.optimization_level, args.device))
    except (OSError, RuntimeError, ValueError, KeyError, StopIteration, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
