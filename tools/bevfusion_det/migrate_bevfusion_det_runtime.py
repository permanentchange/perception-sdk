#!/usr/bin/env python3
"""Explicit offline migration of BEVFusionDet frame fields and legacy cameras."""
import argparse
import math
from pathlib import Path
import sys
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bevfusion_det.bevfusion_det_contract import LEGACY_FRAME_KEYS, read_yaml, validate_runtime_frames

def legacy_preprocessing(width, height, spec):
    """Expand only the known former V2 training rules, never guess calibration."""
    keep, mean, std = spec["crop_keep"], spec["norm_mean"], spec["norm_std"]
    oh, ow = spec["image_size"]
    if not (0 < keep <= 1 and len(mean) == len(std) == 3 and all(math.isfinite(v) for v in mean+std) and all(v > 0 for v in std)):
        raise ValueError("Invalid legacy preprocessing parameters")
    if abs(width/height - 16/9) < .001:
        cw = round(width*keep)
        ch = round(cw*oh/ow)
        left, top = (width-cw)//2, (height-ch)//2
    elif abs(width/height - 5/4) < .001:
        cw, ch, left, top = width, round(width*oh/ow), 0, 0
    else:
        raise ValueError("Unknown legacy crop; provide explicit preprocessing config")
    if not (cw>0 and ch>0 and left>=0 and top>=0 and left+cw<=width and top+ch<=height):
        raise ValueError("Invalid legacy crop")
    return dict(crop=dict(left=left,top=top,width=cw,height=ch),
                resize=dict(width=ow,height=oh,interpolation="bilinear",antialias=True),
                normalize=dict(mean=mean,std=std))

def native_camera(entry, preprocessing):
    return dict(id=entry["id"],source=dict(model="pinhole",width=entry["width"],height=entry["height"]),
                native_calibration={key:entry[key] for key in ("cam2img","cam2lidar","lidar2img")},
                preprocessing=preprocessing)

def choose_preprocessing(template, slot, width, height, spec):
    if template is not None:
        matches=[c for c in template["cameras"] if c["id"]==slot]
        if len(matches)!=1: raise ValueError("Expected one preprocessing template for "+slot)
        pre=matches[0]["preprocessing"]
        if "undistort" in pre: raise ValueError("Native reference images are already rectified")
        return pre
    # Only offline conversion of legacy assets; not an SDK fallback.
    try: return legacy_preprocessing(width,height,spec)
    except KeyError as e: raise ValueError("Supply --preprocess-config with per-camera preprocessing") from e


def migrate_frames(runtime):
    if not isinstance(runtime, dict):
        raise ValueError("runtime.yaml: expected mapping")
    out = dict(runtime)
    old = set(LEGACY_FRAME_KEYS) & set(out)
    new = set(LEGACY_FRAME_KEYS.values()) & set(out)
    if old:
        if new:
            raise ValueError("Do not mix legacy and current frame fields, even with equal values")
        if old != set(LEGACY_FRAME_KEYS):
            raise ValueError("Expected both legacy frame fields: " + ", ".join(LEGACY_FRAME_KEYS))
        for previous, current in LEGACY_FRAME_KEYS.items():
            out[current] = out.pop(previous)
    validate_runtime_frames(out)
    return out


def current_cameras(runtime):
    """Recognize the current camera layout without deriving any preprocessing."""
    cameras = runtime.get("cameras")
    disabled = runtime.get("disabled_camera_ids", [])
    return isinstance(cameras, list) and all(
        isinstance(cam, dict) and isinstance(cam.get("id"), str) and
        not any(key in cam for key in ("width", "height", "intrinsic")) and
        ((isinstance(cam.get("source"), dict) and isinstance(cam.get("preprocessing"), dict))
         or cam["id"] in disabled)
        for cam in cameras)


def migrate(runtime, spec):
    out = migrate_frames(runtime)
    if current_cameras(out):
        if "model_calibrations" in out or "camera_undistortions" in out:
            raise ValueError("Do not mix current and legacy camera representations")
        return out
    if any(isinstance(cam, dict) and ("source" in cam or "preprocessing" in cam)
           for cam in out.get("cameras", [])):
        raise ValueError("Incomplete or mixed current/legacy camera configuration")
    native=out.pop("model_calibrations", [])
    cameras=out.pop("cameras", [])
    raw=out.pop("camera_undistortions", [])
    if bool(native)==bool(cameras) or (native and raw): raise ValueError("Expected one legacy calibration representation")
    by_id={a["id"]:a for a in raw}
    if len(by_id)!=len(raw) or set(by_id)-{c["id"] for c in cameras}: raise ValueError("Invalid raw camera IDs")
    result=[]
    for cam in native or cameras:
        slot=cam["id"]
        if slot in out.get("disabled_camera_ids",[]): continue
        w,h=cam["width"],cam["height"]
        pre=legacy_preprocessing(w,h,spec)
        if native: result.append(native_camera(cam,pre));continue
        if slot in by_id:
            a=by_id[slot]
            if a["model"]!="opencv_fisheye": raise ValueError("Unsupported legacy distortion")
            src=dict(model=a["model"],width=a["source_width"],height=a["source_height"],intrinsic=a["source_intrinsic"],distortion=a["coefficients"])
            pre=dict(undistort=dict(width=w,height=h,intrinsic=cam["intrinsic"],border_rgb=a.get("border_rgb",[0,0,0])),**pre)
        else: src=dict(model="pinhole",width=w,height=h,intrinsic=cam["intrinsic"])
        result.append(dict(id=slot,T_ego_from_camera=cam["T_ego_from_camera"],source=src,preprocessing=pre))
    out["cameras"]=result
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    a=p.parse_args(argv)
    try:
        if a.output.exists() or a.output.is_symlink():
            raise ValueError("Output already exists: " + str(a.output))
        runtime = migrate_frames(read_yaml(a.runtime))
        model = (a.runtime.resolve().parent / runtime["model_config"]).resolve()
        # Renaming fields in a current runtime does not need legacy model metadata
        # or access to the model assets. Only old camera layouts use that metadata.
        spec = None if current_cameras(runtime) else read_yaml(model)["model_spec"]
        out = migrate(runtime, spec)
        out["model_config"] = str(model)
        if out.get("diagnostic_directory"):
            out["diagnostic_directory"] = str((a.runtime.resolve().parent / out["diagnostic_directory"]).resolve())
        serialized = yaml.safe_dump(out, sort_keys=False)
        with a.output.open("x", encoding="utf-8") as f:
            f.write(serialized)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        p.exit(1, f"Error: {exc}\n")
if __name__=="__main__": main()
