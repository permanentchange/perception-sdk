#!/usr/bin/env python3
"""Build one BEVFusionDet precision with target-device trtexec; no publication gate."""
from pathlib import Path
import sys
import shutil
import subprocess

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import source_check, provenance


from cli_common import ArgumentParser, add_input, add_output, add_config, output_path
from algorithm_config import load_config, check
from bevfusion_det.bevfusion_det_contract import validate_runtime_frames
from bevfusion_det.recording import input_sizes


def build(source, output, precision, trtexec, workspace_mib, optimization_level, device, config):
    source, output = source.resolve(), output_path(output)
    if output == source or source in output.parents:
        raise ValueError("Choose an output directory outside the export")
    if output.exists() or output.is_symlink():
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
    check(config, "bevfusion_det", template=True)
    runtime = dict(config["runtime"])
    if device is not None:
        runtime["device_id"] = device
    device = runtime.get("device_id", 0)
    validate_runtime_frames(runtime)
    input_sizes(runtime, export["model_spec"]["camera_slots"])
    for camera in runtime["cameras"]:
        resize = camera["preprocessing"]["resize"]
        if [resize["height"], resize["width"]] != export["model_spec"]["image_size"]:
            raise ValueError("Template resize must match source model image_size")
        if "native_calibration" not in camera and ("T_ego_from_camera" not in camera or "intrinsic" not in camera["source"]):
            raise ValueError("Supply measured camera calibration before deployment")
        if camera["source"]["model"] == "opencv_fisheye" and ("distortion" not in camera["source"] or "undistort" not in camera["preprocessing"]):
            raise ValueError("Fisheye cameras require distortion and explicit undistort preprocessing")
    declared = config.get("model", {})
    for key in ("deployment_format_version", "model_spec", "query_inputs", "classes", "cameras"):
        if key not in declared:
            continue
        value = declared[key]
        if key == "model_spec":
            value = {name: item for name, item in value.items() if name not in ("crop_keep", "norm_mean", "norm_std")}
        if value != model[key]:
            raise ValueError(f"Template conflicts with source model contract: {key}")
    if "graphs" in declared:
        for name, graph in declared["graphs"].items():
            if name not in graphs or any(value != graphs[name].get(key) for key, value in graph.items() if key != "file"):
                raise ValueError(f"Template conflicts with source graph contract: {name}")
    model.pop("kind")
    complete = dict(schema_version=2, kind="bevfusion_det", model=model, runtime=runtime)
    if "tools" in config:
        complete["tools"] = config["tools"]
    check(complete, "bevfusion_det")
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
    with (output / "config.yaml").open("x") as stream:
        yaml.safe_dump(complete, stream, sort_keys=False, allow_unicode=True)
    return output / "config.yaml"


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_input(parser, required=True, help="BEVFusionDet V2 export directory")
    add_output(parser, required=True, help="New deployment directory")
    add_config(parser, required=True, help="Schema-2 config template with confirmed calibration/preprocessing")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32",
                        help="FP32 (no TF32) or TensorRT mixed precision FP16, retaining original graph IO")
    parser.add_argument("--trtexec", default="trtexec")
    parser.add_argument("--workspace-mib", type=int, default=2048)
    parser.add_argument("--optimization-level", type=int, default=3)
    parser.add_argument("--device", type=int)
    args = parser.parse_args(argv)
    try:
        print(build(args.input, args.output, args.precision, args.trtexec,
                    args.workspace_mib, args.optimization_level, args.device, load_config(args.config, "bevfusion_det", template=True)))
    except (OSError, RuntimeError, ValueError, KeyError, StopIteration, yaml.YAMLError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
