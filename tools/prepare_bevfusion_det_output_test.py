#!/usr/bin/env python3
"""Prepare a small real-data output/latency test; does not execute any network."""
import argparse
import hashlib
import json
import math
import pathlib
import pickle
import subprocess
import sys
import numpy as np
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', required=True, type=pathlib.Path)
    p.add_argument('--dataset-root', required=True, type=pathlib.Path)
    p.add_argument('--output-dir', required=True, type=pathlib.Path)
    p.add_argument('--frames', type=int, default=30)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--score-threshold', type=float, default=0.3)
    a = p.parse_args()
    if not math.isfinite(a.score_threshold) or not 0 <= a.score_threshold <= 1:
        p.error('--score-threshold must be finite and in [0,1]')
    if not 20 <= a.frames <= 50:
        p.error('--frames must be in [20,50]')
    output, root = a.output_dir.resolve(), a.dataset_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, '-B', str(pathlib.Path(__file__).with_name('prepare_bevfusion_det_cases.py')),
                    '--package', str(a.package.resolve()), '--output-dir', str(output/'inputs'),
                    '--device', str(a.device), '--score-threshold', str(a.score_threshold)], check=True)
    normal, disabled = '20260419_pici1_0', '20260612_pici2_0'
    cfg = yaml.safe_load((output/'inputs'/(normal+'.config.yaml')).read_text())
    cfg.pop('diagnostic_directory', None)
    annotation = root/'zhzl_bevfusion_infos_test.pkl'
    # Trusted local BEVFusionDet dataset annotation, not a checkpoint.
    data = pickle.load(annotation.open('rb'))['data_list']
    eligible, excluded = [], []
    for index, item in enumerate(data):
        if item['token'] == '8e730b18252844a9b4654c65ba2813d6':
            continue  # Golden frame is measured separately.
        valid = True
        for expected in cfg['model_calibrations']:
            cam = item['images'][expected['id']]
            lc = np.array(cam['lidar2cam'], np.float32)
            cl = np.eye(4, dtype=np.float32)
            cl[:3,:3] = lc[:3,:3].T
            cl[:3,3] = -lc[:3,:3].T @ lc[:3,3]
            k = np.eye(4, dtype=np.float32)
            k[:3,:3] = np.array(cam['cam2img'], np.float32)
            valid &= all(np.array_equal(value.ravel(), np.array(expected[key], np.float32))
                         for key,value in [('cam2img',k),('cam2lidar',cl),('lidar2img',k@lc)])
            valid &= cam['width']==expected['width'] and cam['height']==expected['height']
        if valid:
            eligible.append((index,item))
        else:
            excluded.append(dict(index=index, reason='Calibration/dimensions differ from fixed-instance configuration'))
    if len(eligible) < a.frames:
        raise RuntimeError('Not enough fixed-calibration test frames')
    chosen = [eligible[i] for i in np.linspace(0,len(eligible)-1,a.frames).round().astype(int)]
    jobs, selection = [], []
    files = {}
    for index,item in chosen:
        identity = '%s_test_%d' % (root.name,index)
        point = root/'samples/lidar_point_cloud_0'/item['lidar_points']['lidar_path']
        frame = dict(timestamp_ns=int(point.stem),points=str(point),images=[])
        for name,cam in item['images'].items():
            path = root/'samples'/name/cam['img_path']
            frame['images'].append(dict(id=name,file=str(path)))
            files[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        files[str(point)] = hashlib.sha256(point.read_bytes()).hexdigest()
        filename = output/'inputs'/(identity+'.frame.yaml')
        filename.write_text(yaml.safe_dump(frame,sort_keys=False))
        jobs.append(dict(id=identity,phase='multiframe',frame=str(filename)))
        selection.append(dict(id=identity,annotation_index=index,token=item['token'],
                              scene=item.get('scene_name'),frame_file=str(filename)))
    def write(name,value):
        (output/name).write_text(yaml.safe_dump(value,sort_keys=False))
    def golden_job(identity,phase,repeat=1,**extra):
        return dict(id=identity,phase=phase,repeat=repeat,
                    frame=str(output/'inputs'/(identity+'.frame.yaml')),**extra)
    for identity,name,extra_jobs in [(normal,'normal',jobs),(disabled,'disabled',[])]:
        c = yaml.safe_load((output/'inputs'/(identity+'.config.yaml')).read_text())
        c.pop('diagnostic_directory',None)
        write(name+'.config.yaml',c)
        write(name+'.jobs.yaml',[golden_job(identity,'golden')]+extra_jobs+
              [golden_job(identity,'performance',50,warmup=10),golden_job(identity,'stability',20)])
        c['diagnostic_directory'] = str(output/(name+'-query-diagnostics'))
        write(name+'.query.config.yaml',c)
        write(name+'.query.jobs.yaml',[golden_job(identity,'query_stability',20)])
    (output/'selection.json').write_text(json.dumps(dict(annotation=str(annotation),
        annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
        dataset_total=len(data),eligible_excluding_golden=len(eligible),selection_rule='Evenly spaced annotation indices, exclude Golden; require identical calibration and dimensions',
        excluded=excluded,selected=selection,input_sha256=files),indent=2)+'\n')
    print('Prepared %d distinct test frames and two Golden samples in %s' % (len(selection),output))


if __name__ == '__main__':
    main()
