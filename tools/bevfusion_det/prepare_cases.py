#!/usr/bin/env python3
"""Prepare PUBLIC-API raw-file examples from a frozen bundle (no inference).

NPZ is used only for calibration. No intermediate network/depth/query tensors
are passed to the SDK. JPEG and raw point files are consumed by the C++ example.
"""
import json
import math
import pathlib
import sys
import numpy as np
import yaml
from PIL import Image

if not __package__:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import validate_contract
from bevfusion_det.migrate import native_camera, choose_preprocessing


from algorithm_config import load_config, bevfusion_model
from cli_common import ArgumentParser, add_input, add_output, add_config


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_input(parser, required=True, help="Frozen deployment/reference package directory")
    add_output(parser, required=True, help="New output directory")
    add_config(parser, required=True, help="Complete schema-2 pinhole reference config")
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--score-threshold', type=float, default=0.3)
    args = parser.parse_args(argv)
    if not math.isfinite(args.score_threshold) or not 0 <= args.score_threshold <= 1:
        parser.error('--score-threshold must be finite and in [0,1]')
    root = args.input.resolve()
    complete=load_config(args.config, "bevfusion_det")
    model=validate_contract(bevfusion_model(complete), deployment=True)
    template=complete["runtime"]
    args.output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((root / 'source/validation/cases.json').read_text())
    for case in cases:
        source=(root/'source').resolve()
        def safe(base,name):
            file=(base/name).resolve(strict=True)
            if source not in file.parents or not file.is_file():
                raise ValueError('Unsafe/missing case asset: '+str(name))
            return file
        metadata_path=safe(source,case['metadata'])
        directory=metadata_path.parent
        metadata=json.loads(metadata_path.read_text())
        if metadata['camera_names'] != model['model_spec']['camera_slots']:
            raise ValueError('Case camera slots/spec mismatch')
        sources={}
        for entry in metadata['original_sources']:
            if entry['role'] in sources: raise ValueError('Duplicate source role')
            sources[entry['role']]=safe(directory,entry['file'])
        config = dict(device_id=args.device,
                      point_cloud_frame_id='lidar', ego_frame_id='ego', score_threshold=args.score_threshold,
                      T_ego_from_point_cloud=[0, 0, 0, 1, 0, 0, 0],
                      disabled_camera_ids=[], cameras=[],
                      diagnostic_directory=str((args.output / case['id']).resolve()))
        frame = dict(points=str(sources['points']), images=[], timestamp_ns=0)
        with np.load(safe(source,case['tensors']), allow_pickle=False) as tensors:
            for i, name in enumerate(metadata['camera_names']):
                if not case['camera_valid_mask'][i]:
                    config['disabled_camera_ids'].append(name)
                    continue
                image = sources['camera_%d' % i]
                if image.suffix.lower() not in ('.jpg','.jpeg','.png'):
                    raise ValueError('Expected PNG or JPEG camera source')
                with Image.open(image) as im:
                    w, h = im.size
                entry=dict(id=name, width=w, height=h,
                    cam2img=tensors['cam2img'][0,i].ravel().astype(float).tolist(),
                    cam2lidar=tensors['cam2lidar'][0,i].ravel().astype(float).tolist(),
                    lidar2img=tensors['lidar2img'][0,i].ravel().astype(float).tolist())
                config['cameras'].append(native_camera(entry,choose_preprocessing(template,name,w,h,model['model_spec'])))
                frame['images'].append(dict(id=name, file=str(image)))
        case_config = dict(schema_version=2, kind='bevfusion_det', model=complete['model'], runtime=config)
        for suffix, value in [('config', case_config), ('frame', frame)]:
            (args.output / (case['id'] + '.' + suffix + '.yaml')).write_text(
                yaml.safe_dump(value, sort_keys=False))


if __name__ == '__main__':
    main()
