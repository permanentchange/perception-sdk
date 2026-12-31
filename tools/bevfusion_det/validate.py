#!/usr/bin/env python3
"""Run raw-input C++ inference and isolated C++ module probes against BEVFusionDet.

Always writes an honest report. Exit 1 means strict end-to-end acceptance is
not established, even if all modules execute and isolated numerical gates pass.
No model asset is changed; outputs must be a new directory.
"""
import json
import pathlib
import subprocess
import sys
import numpy as np
import yaml
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment

if not __package__:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from bevfusion_det.bevfusion_det_contract import validate_contract


from algorithm_config import load_config, bevfusion_model
from cli_common import ArgumentParser, add_input, add_output, add_config, output_path


def metric(actual, expected):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        return dict(shape_match=False, actual_shape=list(a.shape), reference_shape=list(b.shape))
    d = a.astype(np.float64) - b.astype(np.float64)
    return dict(shape_match=True, shape=list(a.shape), dtype=str(a.dtype),
                max_abs=float(np.max(np.abs(d), initial=0)), mae=float(np.mean(np.abs(d))),
                relative_l2=float(np.linalg.norm(d.ravel()) / max(np.linalg.norm(b.astype(float).ravel()), 1e-30)),
                exact=bool(np.array_equal(a, b)))


def run(command, log):
    with log.open('w') as stream:
        status = subprocess.run([str(x) for x in command], stdout=stream, stderr=subprocess.STDOUT)
    if status.returncode:
        raise RuntimeError('Command failed (%s), see %s' % (status.returncode, log))


def decode(p,spec):
    scores = p['score'][0].max(0)
    labels = p['score'][0].argmax(0)
    dim = np.exp(p['dim'][0].T)
    xy = p['center'][0].T * np.float32(spec['out_size_factor']) * np.asarray(spec['voxel_size'][:2],np.float32) + np.asarray(spec['pc_range'],np.float32)
    bottom = p['height'][0].T - dim[:, 2:3] / np.float32(2)
    yaw = np.arctan2(p['rot'][0, 0], p['rot'][0, 1])[:, None]
    boxes = np.concatenate([xy, bottom, dim, yaw], axis=1)
    keep = ((boxes[:, :3] >= spec['post_center_range'][:3]) & (boxes[:, :3] <= spec['post_center_range'][3:])).all(1)
    threshold=spec['score_threshold']
    if threshold: keep &= scores>threshold
    boxes[:, 2] += dim[:, 2] / np.float32(2)
    return boxes[keep], scores[keep], labels[keep], np.flatnonzero(keep)


def matches(boxes, scores, labels, ref):
    b = ref['detections.boxes'][:, :7].copy()
    b[:, 2] += b[:, 5] / np.float32(2)
    s, l = ref['detections.scores'], ref['detections.labels']
    cost = np.linalg.norm(boxes[:, None, :3] - b[None, :, :3], axis=-1) + 1000 * (labels[:, None] != l[None])
    i, j = linear_sum_assignment(cost)
    d = boxes[i] - b[j]
    yaw = (d[:, 6] + np.pi) % (2*np.pi) - np.pi
    def group(mask):
        return dict(count=int(mask.sum()),
            max_position_l2_m=float(np.max(np.linalg.norm(d[mask, :3], axis=1), initial=0)),
            max_dimension_abs_m=float(np.max(np.abs(d[mask, 3:6]), initial=0)),
            max_yaw_abs_rad=float(np.max(np.abs(yaw[mask]), initial=0)),
            max_score_abs=float(np.max(np.abs(scores[i[mask]]-s[j[mask]]), initial=0)))
    return dict(actual_count=len(boxes), reference_count=len(b), matched=len(i),
                class_mismatches=int(np.count_nonzero(labels[i] != l[j])),
                all_outputs=group(np.ones(len(i), bool)),
                score_ge_0_001_diagnostic_only=group(np.maximum(scores[i], s[j]) >= .001),
                score_ge_0_01_diagnostic_only=group(np.maximum(scores[i], s[j]) >= .01),
                matching='Hungarian, class-constrained geometric-center distance; NO runtime score filter')


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_input(parser, required=True, help="Frozen deployment/reference package directory")
    parser.add_argument('--build-dir', required=True, type=pathlib.Path)
    add_output(parser, required=True, help="New output directory")
    add_config(parser, required=True, help="Complete schema-2 pinhole reference config")
    parser.add_argument('--device', default=0, type=int)
    args = parser.parse_args(argv)
    package, build, output = args.input.resolve(), args.build_dir.resolve(), output_path(args.output)
    complete=load_config(args.config, 'bevfusion_det')
    model=validate_contract(bevfusion_model(complete), deployment=True)
    spec=model['model_spec']
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output must not exist: {output}")
    output.mkdir(parents=True, exist_ok=False)
    tools = pathlib.Path(__file__).resolve().parent
    run([sys.executable, '-B', tools/'prepare_cases.py', '--input', package,
         '--output', output/'cases', '--device', args.device,
         '--score-threshold', 0.0]+(['--config',args.config] if args.config else []), output/'prepare.log')
    cases = json.loads((package/'source/validation/cases.json').read_text())
    report = dict(format_version=1, package=str(package), device=args.device, cases={},
        criteria=dict(dense='FP32 allclose atol=rtol=1e-4',
          sparse='FP16 relative L2 <= 0.01 AND max_abs <= 0.005 * reference peak',
          pool='FP32 allclose atol=rtol=1e-4 on FIXED original geometry/features/depth',
          preprocessing='Fused images vs CPU fused reference; exact points/indices/counts/VFE; frozen images reported separately',
          strict_end_to_end='Same selected Query candidate set; all matched boxes <= 0.02 m / 0.02 rad, scores <= 0.001; no score filtering'),
        original_repeatability=json.loads((package/'source/validation/reports/original_repeatability.json').read_text()))
    all_modules, all_e2e = True, True
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 4
    session_options.inter_op_num_threads = 1
    bev_control = ort.InferenceSession(str(package/'source/graphs/bev_features.onnx'), session_options,
                                      providers=['CPUExecutionProvider'])
    for case in cases:
        identity = case['id']
        casedir = output/'cases'
        run([build/'bevfusion_det_demo', casedir/(identity+'.config.yaml'),
             casedir/(identity+'.frame.yaml'), casedir/(identity+'.result.yaml')], output/(identity+'.e2e.log'))
        run([build/'bevfusion_det_api_test', casedir/(identity+'.config.yaml')], output/(identity+'.api.log'))
        diag = casedir/identity/'infer_1'
        source = package/'source'/case['tensors']
        with np.load(source, allow_pickle=False) as ref:
            inp = output/'module-inputs'/identity
            inp.mkdir(parents=True)
            keys = ['voxel_features','coors','images','sparse_depth','camera_mask', 'lidar_bev',
                    'camera_bev','features','local_scores','query_ids','geometry','camera_features','depth_probabilities']
            for key in keys:
                ref[key].tofile(inp/(key+'.bin'))
            mod = output/'module-outputs'/identity
            run([build/'bevfusion_det_module_probe', args.config, inp, mod, args.device], output/(identity+'.module.log'))
            result = dict(preprocessing={}, modules={}, propagation={})
            preprocess_ok = True
            for key in ['points','coors','num_points','voxel_features','images','camera_mask']:
                actual, expected = np.load(diag/(key+'.npy')), ref[key]
                if key == 'images':
                    valid = np.asarray(case['camera_valid_mask'])
                    entry = metric(actual[valid], np.load(diag/'images_reference.npy')[valid])
                    entry['legacy_image_comparison'] = metric(actual[valid], expected[valid])
                    entry['disabled_slots_zero'] = bool((actual[~valid] == 0).all())
                    entry['scope'] = 'Enabled slots compared against fused CPU reference; disabled slots zero'
                else:
                    entry = metric(actual, expected)
                entry['passed'] = entry['exact'] and (key!='images' or entry['disabled_slots_zero']);preprocess_ok &= entry['passed']
                result['preprocessing'][key] = entry
            modules_ok = True
            for f in sorted(mod.glob('*.npy')):
                name = f.stem
                if name.startswith('query_decoder.'):
                    key = name.split('.', 1)[1]
                    key = key if key == 'score' else 'prediction.'+key
                elif name.startswith(('camera.', 'bev_features.')):
                    key = name.split('.', 1)[1]
                else:
                    key = name
                a, b = np.load(f), ref[key]
                entry = metric(a, b)
                passed = entry['relative_l2'] <= .01 and entry['max_abs'] <= .005*np.abs(b).max() if name == 'lidar_bev' else np.allclose(a, b, atol=1e-4, rtol=1e-4)
                entry.update(passed=bool(passed), built=True, loaded=True, executed=True, numerically_validated=bool(passed))
                result['modules'][name] = entry;modules_ok &= passed
            if identity == cases[0]['id']:
                fp16_reference = package/'source/validation/sparse_fp16_first_case.npy'
                if fp16_reference.is_file():
                    result['sparse_vs_frozen_fused_fp16'] = metric(np.load(mod/'lidar_bev.npy'), np.load(fp16_reference))
                    result['sparse_vs_frozen_fused_fp16']['reference'] = str(fp16_reference.relative_to(package))
            for key in ['lidar_bev','sparse_depth','geometry','camera_features','depth_probabilities','camera_bev','features','dense_logits','local_scores']:
                a, b = np.load(diag/(key+'.npy')), ref[key]
                if key == 'geometry':
                    a, b = a[:, np.asarray(case['camera_valid_mask'])], b[:, np.asarray(case['camera_valid_mask'])]
                result['propagation'][key] = metric(a, b)
            def pool_indices(geometry):
                step=np.asarray([b[2] for b in spec['pool_bounds']],np.float32)
                origin=np.asarray([b[0]+b[2]/2 for b in spec['pool_bounds']],np.float32)-step/np.float32(2)
                indices = ((geometry-origin)/step).astype(np.int64)
                keep = ((indices>=0)&(indices<[round((b[1]-b[0])/b[2]) for b in spec['pool_bounds']])).all(-1)
                keep &= np.asarray(case['camera_valid_mask'])[None,:,None,None,None]
                return indices, keep
            ia,ka = pool_indices(np.load(diag/'geometry.npy'))
            ib,kb = pool_indices(ref['geometry'])
            geometry_ok = np.array_equal(ka,kb) and np.array_equal(ia[ka],ib[kb])
            result['geometry_pool_membership'] = dict(passed=bool(geometry_ok),
                membership_changes=int(np.count_nonzero(ka!=kb)),
                kept_index_changes=int(np.count_nonzero(ia[ka&kb]!=ib[ka&kb])))
            # Every written depth must originate in a projected source point.
            pixels, candidates = np.load(diag/'depth_pixels.npy'), np.load(diag/'depth_candidates.npy')
            counts = np.bincount(pixels, minlength=spec['num_views']*np.prod(spec['image_size']))
            actual_depth, reference_depth = np.load(diag/'sparse_depth.npy').ravel(), ref['sparse_depth'].ravel()
            unique = counts == 1
            pairs = np.rec.fromarrays([pixels, candidates], names=['pixel','depth'])
            destinations = np.flatnonzero(counts)
            observed = np.rec.fromarrays([destinations, actual_depth[destinations]], names=['pixel','depth'])
            source_membership = bool(np.isin(observed, pairs).all())
            result['sparse_depth_policy'] = dict(
                policy='Original-style unordered CUDA assignment, per-camera 128 threads * 4 elements; not nearest-depth',
                collision_pixels=int(np.count_nonzero(counts > 1)),
                unique_pixel_max_error=float(np.max(np.abs(actual_depth[unique]-reference_depth[unique]), initial=0)),
                occupancy_mismatches=int(np.count_nonzero((actual_depth==0) != (reference_depth==0))),
                every_write_is_source_candidate=source_membership,
                collisions_changed_gt_1e_4=int(np.count_nonzero((counts>1)&(np.abs(actual_depth-reference_depth)>1e-4))))
            q, expected = np.load(diag/'query_ids.npy').ravel(), ref['query_ids'].ravel()
            selection = np.argsort(-np.load(diag/'local_scores.npy').ravel(), kind='stable')[:spec['num_queries']]
            result['queries'] = dict(selector_correct=bool(np.array_equal(q, selection)),
                changed_positions=int(np.count_nonzero(q != expected)),
                added=sorted(int(x) for x in set(q)-set(expected)), removed=sorted(int(x) for x in set(expected)-set(q)))
            # Attribution experiment: leave original Camera BEV untouched and
            # change ONLY LiDAR BEV to the isolated libspconv FP16 output.
            # This is a diagnostic, never the raw-input end-to-end test.
            control = dict(zip([x.name for x in bev_control.get_outputs()], bev_control.run(None,
                dict(camera_bev=ref['camera_bev'], lidar_bev=np.load(mod/'lidar_bev.npy')))))
            cq = np.argsort(-control['local_scores'].ravel(), kind='stable')[:spec['num_queries']]
            result['lidar_only_onnx_control'] = dict(
                source='Original Camera BEV + isolated libspconv LiDAR BEV -> frozen ONNX Runtime BEV graph',
                changed_positions=int(np.count_nonzero(cq != expected)),
                added=sorted(int(x) for x in set(cq)-set(expected)),
                removed=sorted(int(x) for x in set(expected)-set(cq)))
            np.savez(output/(identity+'.lidar_only_control.npz'), **control, query_ids=cq[None])
            p = {key:np.load(diag/('prediction.'+key+'.npy')) for key in ['score','center','height','dim','rot','vel']}
            boxes,scores,labels,offsets = decode(p,spec)
            public = yaml.safe_load((casedir/(identity+'.result.yaml')).read_text())
            objects = public['detections']
            public_boxes = np.array([x['box'] for x in objects], np.float32).reshape(-1,7)
            result['decode'] = dict(passed=bool(np.allclose(public_boxes, boxes, atol=1e-5, rtol=1e-5)
                    and np.array_equal([x['class_id'] for x in objects], labels)
                    and np.allclose([x['score'] for x in objects],scores,atol=1e-7)
                    and not any(x['velocity_known'] for x in objects)),
                    bottom_z_filter_before_geometric_center=True, nms=False, score_filter=False)
            result['detections'] = matches(public_boxes, scores, labels, ref)
            result['elapsed_ms_with_diagnostics'] = public['elapsed_ms']
            same_candidates = not result['queries']['added'] and not result['queries']['removed']
            m = result['detections'];allout = m['all_outputs']
            e2e_ok = same_candidates and m['class_mismatches']==0 and m['actual_count']==m['reference_count'] and allout['max_position_l2_m']<=.02 and allout['max_dimension_abs_m']<=.02 and allout['max_yaw_abs_rad']<=.02 and allout['max_score_abs']<=.001
            result['isolated_modules_passed'] = bool(modules_ok)
            result['strict_end_to_end_passed'] = bool(e2e_ok)
            result['complete_raw_input_pipeline_executed'] = True
            all_modules &= bool(modules_ok and preprocess_ok and geometry_ok and source_membership and result['decode']['passed'] and result['queries']['selector_correct'])
            all_e2e &= bool(e2e_ok)
            report['cases'][identity] = result
    report['isolated_acceptance_passed'] = all_modules
    report['strict_end_to_end_acceptance_passed'] = all_e2e
    report['stage3_complete'] = all_modules and all_e2e
    (output/'validation-report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ['isolated_acceptance_passed','strict_end_to_end_acceptance_passed','stage3_complete']},indent=2))
    return 0 if report['stage3_complete'] else 1


if __name__ == '__main__':
    sys.exit(main())
