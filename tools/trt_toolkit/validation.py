"""Fixed-input Engine vs CPU ONNX Runtime and optional original-reference checks."""

from pathlib import Path

import numpy as np

from .common import sha256
from .engine import Runtime


def metrics(actual, reference, threshold):
    if actual.shape != reference.shape:
        raise ValueError('Output shape mismatch: %s != %s' % (actual.shape,reference.shape))
    if actual.dtype != reference.dtype:
        raise ValueError('Output dtype mismatch: %s != %s' % (actual.dtype,reference.dtype))
    error = np.abs(actual.astype(np.float64)-reference.astype(np.float64))
    finite = bool(np.isfinite(actual).all() and np.isfinite(reference).all())
    if not finite:
        return dict(shape=list(actual.shape),dtype=str(actual.dtype),finite=False,
                    max_abs=None,mae=None,relative_l2=None,max_abs_over_reference_peak=None,
                    passed=False,threshold=threshold,reason='Non-finite Engine/reference output')
    peak = float(np.abs(reference).max(initial=0))
    result = dict(shape=list(actual.shape),dtype=str(actual.dtype),finite=finite,
                  max_abs=float(error.max(initial=0)),mae=float(error.mean()) if error.size else 0.,
                  relative_l2=float(np.linalg.norm(error.ravel())/max(np.linalg.norm(reference.astype(np.float64).ravel()),1e-12)),
                  max_abs_over_reference_peak=float(error.max(initial=0)/max(peak,1e-12)), threshold=threshold)
    if actual.dtype.kind in 'biu':
        result['passed'] = bool(np.array_equal(actual,reference))
    elif threshold.get('mode','allclose') == 'allclose':
        result['passed'] = finite and bool(np.allclose(actual,reference,atol=threshold['atol'],rtol=threshold['rtol']))
    else:
        result['passed'] = finite and result['relative_l2'] <= threshold['relative_l2'] and result['max_abs_over_reference_peak'] <= threshold['max_abs_over_reference_peak']
        if 'max_abs' in threshold:
            result['passed'] &= result['max_abs'] <= threshold['max_abs']
    return result


def load_array(spec, base):
    path = Path(spec['file'])
    if not path.is_absolute():
        path = Path(base)/path
    loaded = np.load(path,allow_pickle=False)
    if isinstance(loaded,np.lib.npyio.NpzFile):
        try:
            return loaded[spec['key']].copy()
        finally:
            loaded.close()
    if spec.get('key'):
        raise ValueError('NPY input must not declare an NPZ key')
    return loaded


def validate_engine(engine_path, cases, gpu, onnx_path=None, threshold=None,
                    output_thresholds=None, base='.', output_dir=None, warmup=2, iterations=10):
    threshold = threshold or dict(mode='allclose',atol=1e-4,rtol=1e-4)
    output_thresholds = output_thresholds or {}
    runtime = Runtime(engine_path,gpu)
    session = None
    if onnx_path:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        session=ort.InferenceSession(str(onnx_path),options,providers=['CPUExecutionProvider'])
    reports=[]
    for case in cases:
        inputs={name:load_array(value,base) for name,value in case['inputs'].items()}
        result,timing=runtime.run(inputs,case.get('profile',0),warmup,iterations)
        references={}
        if session:
            references['onnxruntime'] = dict(zip([v.name for v in session.get_outputs()],session.run(None,inputs)))
        if case.get('outputs'):
            references['pytorch_reference']={name:load_array(value,base) for name,value in case['outputs'].items()}
        if not references:
            raise ValueError('Validation needs ONNX Runtime or fixed expected output arrays')
        comparisons={}
        for source,expected in references.items():
            if set(expected) != set(result):
                raise ValueError('Output names disagree with ' + source)
            comparisons[source]={name:metrics(value,expected[name],output_thresholds.get(name,threshold)) for name,value in result.items()}
        if output_dir:
            Path(output_dir).mkdir(parents=True,exist_ok=True)
            np.savez_compressed(Path(output_dir)/(case['id']+'.npz'),**result)
        reports.append(dict(id=case['id'],profile=case.get('profile',0),timing=timing,
                            inputs={name:dict(shape=list(value.shape),dtype=str(value.dtype)) for name,value in inputs.items()},
                            comparisons=comparisons,
                            passed=all(v['passed'] for c in comparisons.values() for v in c.values())))
    if not reports:
        raise ValueError('No validation cases supplied')
    flat=[dict(case=case['id'],reference=source,tensor=name,**value) for case in reports
          for source,values in case['comparisons'].items() for name,value in values.items()]
    return dict(status=dict(built=True,loaded=True,executed=True,numerically_validated=all(v['passed'] for v in reports)),
                engine_sha256=sha256(engine_path),onnx_sha256=sha256(onnx_path) if onnx_path else None,
                fixed_query_policy='All inputs, including any query indices, taken verbatim from each case; no regeneration or sorting',
                cases=reports,non_finite_outputs=[v for v in flat if not v['finite']],
                worst_max_abs=max(flat,key=lambda v:v['max_abs'] if v['max_abs'] is not None else float('inf')),
                worst_relative_l2=max(flat,key=lambda v:v['relative_l2'] if v['relative_l2'] is not None else float('inf')))
