#!/usr/bin/env python3
"""Summarize the simple public-API batch test; no network execution."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
import compare_detections


def latency(values):
    a = np.asarray(values, float)
    return dict(n=len(a),mean=float(a.mean()),p50=float(np.percentile(a,50)),
                p95=float(np.percentile(a,95)),min=float(a.min()),max=float(a.max()))


def objects(record):
    return [(int(o['class_id']),tuple(o['box']),float(o['score'])) for o in record['detections']]


def stats(records):
    successful = [r for r in records if r['success']]
    detections = [d for r in successful for d in r['detections']]
    classes = Counter(d['class_id'] for d in detections)
    scores = np.array([d['score'] for d in detections],float)
    boxes = np.array([d['box'] for d in detections],float).reshape(-1,7)
    return dict(frames=len(records),successful=len(successful),failed=len(records)-len(successful),
        detections=len(detections),counts=[len(r['detections']) for r in successful],
        class_counts={str(c):classes[c] for c in range(9)},
        score_quantiles=dict(zip(['min','p25','p50','p75','p90','p95','p99','max'],np.quantile(scores,[0,.25,.5,.75,.9,.95,.99,1]).tolist())) if scores.size else {},
        score_bins={label:int(mask.sum()) for label,mask in [
            ('zero',scores==0),('0_to_0.001',(scores>0)&(scores<.001)),
            ('0.001_to_0.01',(scores>=.001)&(scores<.01)),
            ('0.01_to_0.1',(scores>=.01)&(scores<.1)),('0.1_to_1',scores>=.1)]},
        empty_frames=[r['id'] for r in successful if not r['detections']],
        nonfinite_boxes=int(np.count_nonzero(~np.isfinite(boxes).all(1))),
        nonfinite_scores=int(np.count_nonzero(~np.isfinite(scores))),
        nonpositive_dimensions=int(np.count_nonzero((boxes[:,3:6]<=0).any(1))),
        scores_outside_0_1=int(np.count_nonzero((scores<0)|(scores>1))),
        invalid_class_ids=int(sum(c<0 or c>=9 for c in (d['class_id'] for d in detections))),
        box_min=boxes.min(0).tolist() if len(boxes) else [],box_max=boxes.max(0).tolist() if len(boxes) else [])


def stability(records):
    runs = [objects(r) for r in records if r['success']]
    hist = [tuple(Counter(d[0] for d in r)[c] for c in range(9)) for r in runs]
    maximum = dict(center_l2_m=0.,dimension_abs_m=0.,yaw_abs_rad=0.,score_abs=0.)
    worst_pairs = {}
    max_unmatched = 0
    for i,j in itertools.combinations(range(len(runs)),2):
        pairs = []
        for cls in range(9):
            left = [d for d in runs[i] if d[0]==cls]
            right = [d for d in runs[j] if d[0]==cls]
            if not left or not right:
                continue
            a,b = np.array([d[1] for d in left]),np.array([d[1] for d in right])
            u,v = linear_sum_assignment(np.linalg.norm(a[:,None,:3]-b[None,:,:3],axis=-1))
            pairs.extend((left[x],right[y]) for x,y in zip(u,v))
        max_unmatched=max(max_unmatched,len(runs[i])+len(runs[j])-2*len(pairs))
        for a,b in pairs:
            d=np.asarray(a[1])-np.asarray(b[1])
            metrics=dict(center_l2_m=float(np.linalg.norm(d[:3])),dimension_abs_m=float(np.abs(d[3:6]).max()),
                         yaw_abs_rad=float(abs((d[6]+np.pi)%(2*np.pi)-np.pi)),score_abs=abs(a[2]-b[2]))
            for key,value in metrics.items():
                if value>maximum[key]:
                    maximum[key]=value;worst_pairs[key]=[i,j]
    return dict(runs=len(records),failures=sum(not r['success'] for r in records),
        detection_count_values=sorted(set(len(r) for r in runs)),class_histogram_variants=len(set(hist)),
        class_histogram_changed_vs_first=sum(h!=hist[0] for h in hist[1:]),
        pairwise_max_changes=maximum,worst_run_pairs=worst_pairs,max_unmatched_due_to_class_or_count=max_unmatched,
        association='All 190 run pairs; same-class Hungarian center distance, no geometric gate, all returned detections retained')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',required=True,type=Path)
    p.add_argument('--package',required=True,type=Path)
    p.add_argument('--prune-query-tensors',action='store_true',help='Remove new test diagnostic NPYs except Query IDs; retain JSONL/results')
    a=p.parse_args();root=a.directory.resolve();report_path=root/'summary.json'
    if report_path.exists():
        p.error('summary.json already exists')
    data={};metadata={}
    for name in ['normal','disabled','normal.query','disabled.query']:
        rows=[json.loads(line) for line in (root/(name+'.jsonl')).read_text().splitlines()]
        metadata[name]=rows[0];data[name]=rows[1:]
    baseline=[r for name in ['normal','disabled'] for r in data[name] if r['phase'] in ['golden','multiframe']]
    multi=[r for r in data['normal'] if r['phase']=='multiframe']
    report=dict(stage3_strict_acceptance='unchanged: NOT PASSED',initialization_ms={n:m['initialization_ms'] for n,m in metadata.items()},
                classes=metadata['normal']['classes'],real_frame_outputs=stats(baseline),multiframe_outputs=stats(multi),
                performance={},stability={},query_stability={},records={n:len(v) for n,v in data.items()},
                total_infer_calls=sum(len(v) for v in data.values()),failed_infer_calls=sum(not r['success'] for v in data.values() for r in v))
    report['performance']['multiframe']=latency([r['elapsed_ms'] for r in multi if r['success']])
    references={};candidates={};report['score_threshold']={}
    for name in ['normal','disabled']:
        perf=[r for r in data[name] if r['phase']=='performance' and r['success']]
        if len(perf)!=50 or sum(r['phase']=='warmup' for r in data[name])!=10:
            raise RuntimeError('Expected 10 warmups + 50 measurements')
        report['performance'][name]=latency([r['elapsed_ms'] for r in perf])
        for phase,key in [('stability',name),('query_stability',name+'.query')]:
            rows=[r for r in data[key] if r['phase']==phase]
            if len(rows)!=20:raise RuntimeError('Expected 20 stability runs')
            report['stability'][key]=stability(rows)
        queries=np.stack([np.load(root/(name+'-query-diagnostics')/('infer_%d'%(i+1))/'query_ids.npy').ravel() for i in range(20)])
        sets=[frozenset(q.tolist()) for q in queries]
        report['query_stability'][name]=dict(runs=20,distinct_orderings=len({tuple(q) for q in queries}),
            distinct_candidate_sets=len(set(sets)),runs_changed_order_vs_first=int(np.count_nonzero((queries!=queries[0]).any(1))),
            max_changed_positions_vs_first=int(np.count_nonzero(queries!=queries[0],axis=1).max()),
            max_symmetric_set_difference=max(len(x^y) for x,y in itertools.combinations(sets,2)),
            scope='Separate 20-run process with existing full Tensor diagnostics; excluded from performance measurements')
        np.save(root/(name+'.queries.npy'),queries)
        golden=next(r for r in data[name] if r['phase']=='golden');identity=golden['id']
        config = yaml.safe_load((root/(name+'.config.yaml')).read_text())
        threshold = np.float32(config.get('score_threshold', 0.3))
        report['score_threshold'][name] = float(threshold)
        with np.load(a.package/'source/validation/cases'/identity/'tensors.npz') as ref:
            boxes=ref['detections.boxes'][:,:7].copy();boxes[:,2]+=boxes[:,5]/2
            references[identity]=[(int(l),tuple(map(float,b)),float(s)) for l,b,s in zip(ref['detections.labels'],boxes,ref['detections.scores']) if threshold == 0 or s >= threshold]
        candidates[identity]=objects(golden)
    comparison=compare_detections.compare(references,candidates,min_iou=.5,max_center=.5)
    comparison['association_gates']=dict(same_class=True,min_bev_iou=.5,max_center_m=.5)
    for item in comparison['details']:
        key=item['file']
        for role,source in [('reference',references),('candidate',candidates)]:
            item[role+'_only_objects']=[dict(index=i,class_id=source[key][i][0],box=source[key][i][1],score=source[key][i][2]) for i in item[role+'_only_indices']]
    (root/'golden-comparison.json').write_text(json.dumps(comparison,indent=2,allow_nan=False)+'\n')
    report['golden_comparison']='golden-comparison.json'
    (root/'per-frame.json').write_text(json.dumps([dict(id=r['id'],success=r['success'],elapsed_ms=r.get('elapsed_ms'),count=len(r.get('detections',[])),class_counts=dict(Counter(d['class_id'] for d in r.get('detections',[])))) for r in baseline],indent=2)+'\n')
    if a.prune_query_tensors:
        removed=0
        for name in ['normal','disabled']:
            for path in (root/(name+'-query-diagnostics')).glob('infer_*/*.npy'):
                if path.name!='query_ids.npy':path.unlink();removed+=1
        report['pruned_new_test_non_query_tensors']=removed
    report_path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ['total_infer_calls','failed_infer_calls','performance','query_stability']},indent=2))


if __name__=='__main__':
    main()
