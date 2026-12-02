"""Generic TensorRT 10 name-based build/inspect/execute API, no model assumptions."""

import ctypes as C
import json
from pathlib import Path
import re
import time

import numpy as np

from .common import sha256, write_json


def logger(path=None):
    import tensorrt as trt
    class Log(trt.ILogger):
        def __init__(self):
            super().__init__()
            self.errors = []

        def log(self, severity, message):
            line = '%s %s' % (severity, message)
            if severity <= trt.ILogger.Severity.ERROR:
                self.errors.append(line)
            if path:
                with Path(path).open('a') as stream:
                    stream.write(line + '\n')
            if severity <= trt.ILogger.Severity.WARNING:
                print(line, flush=True)
    return Log()


def dtype_name(dtype):
    import tensorrt as trt
    return np.dtype(trt.nptype(dtype)).name


def trt_dtype(name):
    import tensorrt as trt
    types = {name: getattr(trt,name) for name in ('float32','float16','int8','int32','int64','bool','uint8')}
    if name not in types:
        raise ValueError('Unsupported IO dtype: ' + name)
    return types[name]


def validate_profiles(shapes, profiles):
    """Validate rank/static dimensions/bounds before spending GPU build time."""
    dynamic = {name for name, shape in shapes.items() if -1 in shape}
    if dynamic and not profiles:
        raise ValueError('Dynamic inputs require explicit min/opt/max profiles: ' + str(sorted(dynamic)))
    for profile in profiles:
        if set(profile) != dynamic:
            raise ValueError('Profile keys must exactly match dynamic data inputs: ' + str(sorted(dynamic)))
        for name, bounds in profile.items():
            if set(bounds) != {'min','opt','max'}:
                raise ValueError('Profile requires min/opt/max for ' + name)
            values = [bounds[k] for k in ('min','opt','max')]
            if any(not isinstance(v,list) or len(v) != len(shapes[name]) or
                   any(type(d) is not int or d < 1 for d in v) for v in values):
                raise ValueError('Invalid profile rank/dimensions: ' + name)
            for i, dimension in enumerate(shapes[name]):
                lo,opt,hi = (v[i] for v in values)
                if not lo <= opt <= hi or (dimension != -1 and (lo,opt,hi) != (dimension,)*3):
                    raise ValueError('Unordered profile or changed static dimension: ' + name)


def inspect(engine):
    import tensorrt as trt
    tensors = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(name)
        item = dict(name=name, mode='input' if mode == trt.TensorIOMode.INPUT else 'output',
                    dtype=dtype_name(engine.get_tensor_dtype(name)), shape=list(engine.get_tensor_shape(name)),
                    format=str(engine.get_tensor_format(name)), format_description=engine.get_tensor_format_desc(name),
                    location=str(engine.get_tensor_location(name)),
                    shape_inference_io=engine.is_shape_inference_io(name), profiles=[])
        if mode == trt.TensorIOMode.INPUT and not item['shape_inference_io']:
            for profile in range(engine.num_optimization_profiles):
                bounds = engine.get_tensor_profile_shape(name,profile)
                item['profiles'].append(dict(min=list(bounds[0]),opt=list(bounds[1]),max=list(bounds[2])))
        tensors.append(item)
    inspector = engine.create_engine_inspector()
    layer_info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    try:
        layers = json.loads(layer_info)
    except json.JSONDecodeError:
        layers = dict(raw=layer_info)
    return dict(tensors=tensors, optimization_profiles=engine.num_optimization_profiles,
                device_memory_size=engine.device_memory_size_v2, layers=layers)


class Runtime:
    def __init__(self, path, gpu, log_path=None):
        import tensorrt as trt
        self.gpu = gpu
        self.log = logger(log_path)
        trt.init_libnvinfer_plugins(self.log,'')
        self.runtime = trt.Runtime(self.log)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError('Engine deserialization failed: ' + str(self.log.errors))
        self.metadata = inspect(self.engine)

    def run(self, inputs, profile=0, warmup=2, iterations=10):
        import tensorrt as trt
        if not 0 <= profile < self.engine.num_optimization_profiles or warmup < 0 or iterations < 1:
            raise ValueError('Invalid profile/warmup/iteration count')
        expected = {v['name']:v for v in self.metadata['tensors'] if v['mode']=='input'}
        if set(inputs) != set(expected):
            raise ValueError('Engine input names disagree: ' + str(set(inputs)^set(expected)))
        context = self.engine.create_execution_context()
        if context is None:
            raise RuntimeError('Could not create execution context')
        stream = self.gpu.stream()
        pointers, arrays, events = [], {}, []
        try:
            if not context.set_optimization_profile_async(profile,stream.value):
                raise RuntimeError('Could not activate profile')
            for name, array in inputs.items():
                item = expected[name]
                if np.dtype(array.dtype).name != item['dtype']:
                    raise ValueError(name + ': input dtype must match Engine exactly; no implicit cast')
                if not context.set_input_shape(name,array.shape):
                    raise ValueError('Input shape rejected: ' + name)
                if item['shape_inference_io']:
                    raise ValueError('Shape-tensor IO execution not implemented; data-input dynamic profiles are supported')
            missing = context.infer_shapes()
            if missing:
                raise ValueError('Unspecified shape inference inputs: ' + str(missing))
            for item in self.metadata['tensors']:
                name = item['name']
                shape = tuple(context.get_tensor_shape(name))
                if any(d < 0 for d in shape):
                    raise ValueError('Data-dependent output allocation is not supported: ' + name)
                if self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR:
                    raise ValueError('Offline runner requires LINEAR IO: ' + name)
                array = np.ascontiguousarray(inputs[name]) if item['mode']=='input' else np.empty(shape,dtype=item['dtype'])
                arrays[name] = array
                if self.engine.get_tensor_location(name) == trt.TensorLocation.HOST:
                    address = array.ctypes.data
                else:
                    pointer = self.gpu.malloc(array.nbytes)
                    pointers.append(pointer)
                    address = pointer.value
                    if item['mode']=='input':
                        self.gpu.call('cudaMemcpyAsync',pointer,C.c_void_p(array.ctypes.data),array.nbytes,1,stream)
                if not context.set_tensor_address(name,address):
                    raise RuntimeError('Could not bind Tensor: ' + name)
            for _ in range(warmup):
                if not context.execute_async_v3(stream.value):
                    raise RuntimeError('Engine warmup failed')
            timings = []
            start,end = self.gpu.event(),self.gpu.event()
            events.extend([start,end])
            for _ in range(iterations):
                self.gpu.call('cudaEventRecord',start,stream)
                if not context.execute_async_v3(stream.value):
                    raise RuntimeError('Engine execution failed')
                self.gpu.call('cudaEventRecord',end,stream)
                self.gpu.call('cudaEventSynchronize',end)
                elapsed = C.c_float()
                self.gpu.call('cudaEventElapsedTime',C.byref(elapsed),start,end)
                timings.append(elapsed.value)
            outputs = {}
            for item in self.metadata['tensors']:
                name = item['name']
                if item['mode']=='output':
                    outputs[name] = arrays[name]
                    if self.engine.get_tensor_location(name) == trt.TensorLocation.DEVICE:
                        self.gpu.call('cudaMemcpyAsync',C.c_void_p(arrays[name].ctypes.data),
                                      C.c_void_p(context.get_tensor_address(name)), arrays[name].nbytes,2,stream)
            self.gpu.call('cudaStreamSynchronize',stream)
            return outputs, dict(iterations=iterations,warmup=warmup,scope='CUDA execution only; excludes host transfers',
                                 mean_ms=float(np.mean(timings)),p50_ms=float(np.median(timings)),
                                 p95_ms=float(np.percentile(timings,95)))
        finally:
            # Keep context and host arrays alive until all submitted work drains.
            try:
                self.gpu.call('cudaStreamSynchronize',stream)
            finally:
                for event in events:
                    self.gpu.call('cudaEventDestroy',event)
                for pointer in pointers:
                    self.gpu.call('cudaFree',pointer)
                self.gpu.call('cudaStreamDestroy',stream)


def build(onnx_path, directory, gpu, environment, precision='fp32', profiles=None,
          input_types=None, output_types=None, constraints=None, workspace_mib=4096,
          optimization_level=3, timing_cache=None):
    import onnx
    import tensorrt as trt
    profiles, constraints = profiles or [], constraints or []
    if precision not in ('fp32','fp16') or not 0 <= optimization_level <= 5 or workspace_mib < 1:
        raise ValueError('Invalid precision/optimization level/workspace')
    source = Path(onnx_path).resolve(strict=True)
    source_digest=sha256(source)
    header=onnx.load(str(source),load_external_data=False)
    external_files={}
    for tensor in header.graph.initializer:
        if tensor.data_location==onnx.TensorProto.EXTERNAL:
            attributes={entry.key:entry.value for entry in tensor.external_data}
            relative=attributes.get('location','')
            external=(source.parent/relative).resolve()
            if not relative or Path(relative).is_absolute() or source.parent not in external.parents or not external.is_file():
                raise ValueError('ONNX external data must be a relative file under its model directory')
            external_files[relative]=sha256(external)
    model = onnx.load(str(source))
    onnx.checker.check_model(model,full_check=True)
    if any(n.domain not in ('','ai.onnx') for n in model.graph.node):
        raise ValueError('Custom ONNX domains are not accepted by standard ONNX builder')
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    log = logger(directory/'builder.log')
    trt.init_libnvinfer_plugins(log,'')
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network,log)
    if not parser.parse_from_file(str(source)):
        raise RuntimeError('TensorRT ONNX parser failed: ' + '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    shapes = {network.get_input(i).name:list(network.get_input(i).shape) for i in range(network.num_inputs)}
    if any(network.get_input(i).is_shape_tensor for i in range(network.num_inputs)):
        raise ValueError('Explicit shape-tensor inputs are not supported by this toolkit version')
    validate_profiles(shapes,profiles)
    for role, overrides in (('input',input_types or {}),('output',output_types or {})):
        tensors = [getattr(network,'get_'+role)(i) for i in range(getattr(network,'num_'+role+'s'))]
        if not set(overrides) <= {t.name for t in tensors}:
            raise ValueError('Unknown ' + role + ' type override')
        for tensor in tensors:
            tensor.allowed_formats = 1 << int(trt.TensorFormat.LINEAR)
            if tensor.name in overrides:
                tensor.dtype = trt_dtype(overrides[tensor.name])
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == 'fp16':
        config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,workspace_mib*1024*1024)
    config.builder_optimization_level = optimization_level
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    for bounds in profiles:
        profile = builder.create_optimization_profile()
        for name, value in bounds.items():
            # TensorRT 10.3 Python set_shape returns None, raises on failure.
            profile.set_shape(name,value['min'],value['opt'],value['max'])
        if config.add_optimization_profile(profile) < 0:
            raise ValueError('TensorRT rejected optimization profile')
    applied = []
    for constraint in constraints:
        matches = []
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if re.search(constraint['pattern'],layer.name):
                layer.precision = trt_dtype(constraint['precision'])
                for j in range(layer.num_outputs):
                    if layer.get_output(j).dtype in (trt.float32,trt.float16):
                        layer.set_output_type(j,trt_dtype(constraint['precision']))
                matches.append(layer.name)
        if not matches:
            raise ValueError('Layer constraint matches no layer: ' + constraint['pattern'])
        applied.append(dict(constraint=constraint,layers=matches))
    if constraints:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    cached = Path(timing_cache).read_bytes() if timing_cache else b''
    cache = config.create_timing_cache(cached)
    if not config.set_timing_cache(cache,False):
        raise ValueError('Incompatible timing cache')
    started = time.monotonic()
    print('Building', source.name, precision, flush=True)
    serialized = builder.build_serialized_network(network,config)
    if serialized is None:
        raise RuntimeError('Engine build failed: ' + str(log.errors))
    path = directory/'model.engine'
    if sha256(source)!=source_digest or any(sha256(source.parent/p)!=digest for p,digest in external_files.items()):
        raise ValueError('ONNX/external weights changed during build')
    path.write_bytes(bytes(serialized))
    (directory/'timing.cache').write_bytes(bytes(config.get_timing_cache().serialize()))
    from .environment import actual_environment
    _,environment=actual_environment(environment['tensorrt_root'],environment['cuda_root'],gpu.device)
    runtime = Runtime(path,gpu,directory/'load.log')
    metadata = dict(runtime.metadata)
    write_json(directory/'engine-inspector.json',metadata.pop('layers'))
    report = dict(status=dict(built=True,loaded=True,executed=False,numerically_validated=False),
                  onnx=dict(original_path=str(source),sha256=source_digest,external_data_sha256=external_files),
                  engine=dict(file='model.engine',sha256=sha256(path),bytes=path.stat().st_size),
                  precision=precision, tf32=False, io_format='LINEAR',
                  profiles=profiles, input_type_overrides=input_types or {},output_type_overrides=output_types or {},
                  precision_constraints=applied, workspace_mib=workspace_mib,
                  optimization_level=optimization_level, build_seconds=time.monotonic()-started,
                  environment=environment, command=__import__('sys').argv,
                  timing_cache_input=None if not timing_cache else dict(path=str(timing_cache),sha256=sha256(timing_cache)),
                  contract=metadata, precision_note='FP16 enables mixed-precision tactics; FP32 IO is retained unless explicitly overridden; actual layer formats are in engine-inspector.json')
    write_json(directory/'build.json',report)
    return report
