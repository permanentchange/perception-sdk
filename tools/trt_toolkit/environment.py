"""Use a selected TensorRT distribution, never the ambient Python TRT/PATH."""

import ctypes
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import zipfile

from .common import sha256


def distribution(root, cuda):
    root, cuda = Path(root).resolve(strict=True), Path(cuda).resolve(strict=True)
    header = (root/'include/NvInferVersion.h').read_text()
    version = tuple(int(re.search(r'#define NV_TENSORRT_' + key + r'\s+(\d+)', header).group(1))
                    for key in ('MAJOR','MINOR','PATCH','BUILD'))
    if version[:2] < (10,3) or version[0] != 10:
        raise ValueError('Offline toolkit currently supports TensorRT 10.3+ within major 10; selected ' + str(version))
    for path in (root/'lib/libnvinfer.so.10', root/'lib/libnvonnxparser.so.10',
                 root/'lib/libnvinfer_plugin.so.10', cuda/'lib64/libcudart.so.12'):
        if not path.is_file():
            raise FileNotFoundError('Missing selected runtime dependency: ' + str(path))
    abi = 'cp%d%d' % sys.version_info[:2]
    wheels = sorted((root/'python').glob('tensorrt-*-' + abi + '-none-linux_' + platform.machine() + '.whl'))
    if len(wheels) != 1:
        raise ValueError('Need exactly one TensorRT distribution Python wheel for ' + abi)
    return root, cuda, version, wheels[0]


def launch(script, args):
    """Extract SDK-supplied bindings to a private cache; no pip/environment install."""
    root, cuda, version, wheel = distribution(args.tensorrt_root, args.cuda_root)
    digest = sha256(wheel)
    cache = Path(args.runtime_cache).expanduser().resolve()/digest
    if not (cache/'tensorrt/tensorrt.so').is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.bindings-', dir=str(cache.parent)) as temp:
            with zipfile.ZipFile(wheel) as archive:
                for entry in archive.namelist():
                    if entry.startswith('/') or '..' in Path(entry).parts:
                        raise ValueError('Unsafe wheel member')
                archive.extractall(temp)
            try:
                os.rename(temp, cache)
            except FileExistsError:
                pass
    # Verify the cached extension against the selected wheel before use.
    with zipfile.ZipFile(wheel) as archive:
        import hashlib
        for member in ('tensorrt/__init__.py','tensorrt/tensorrt.so'):
            if hashlib.sha256(archive.read(member)).hexdigest() != sha256(cache/member):
                raise ValueError('Cached binding integrity mismatch')
    env = dict(os.environ)
    env['PYTHONPATH'] = str(cache)
    # Intentionally do not inherit a competing TRT/CUDA LD_LIBRARY_PATH.
    env['LD_LIBRARY_PATH'] = str(root/'lib') + ':' + str(cuda/'lib64')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PERCEPTION_TRT_WHEEL_SHA256'] = digest
    command = [sys.executable, '-B', str(script), '--_worker'] + sys.argv[1:]
    return subprocess.call(command, env=env)


def actual_environment(root, cuda, device):
    import tensorrt as trt
    from .cuda import CUDA
    root, cuda, version, wheel = distribution(root, cuda)
    if tuple(map(int, trt.__version__.split('.'))) != version[:3]:
        raise ValueError('Python TensorRT version disagrees with selected headers')
    gpu = CUDA(cuda, device)
    # Force selected parser/plugin to be loaded before recording /proc maps.
    ctypes.CDLL(str(root/'lib/libnvonnxparser.so.10'))
    ctypes.CDLL(str(root/'lib/libnvinfer_plugin.so.10'))
    paths = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        candidate = line.split()[-1]
        if candidate.startswith('/') and any(name in Path(candidate).name for name in (
                    'libnvinfer', 'libnvonnxparser', 'libcudart', 'libcuda.so', 'libcublas', 'libcudnn', 'libnvrtc', 'libnvJitLink')):
            paths.add(str(Path(candidate).resolve()))
    for path in paths:
        name = Path(path).name
        if (name.startswith(('libnvinfer','libnvonnxparser')) and root not in Path(path).parents
                or name.startswith('libcudart') and cuda not in Path(path).parents):
            raise ValueError('Mixed TensorRT/CUDA runtime loaded: ' + path)
    info = dict(python=sys.version, python_executable=sys.executable, architecture=platform.machine(), operating_system=platform.platform(),
                tensorrt_version=trt.__version__, tensorrt_header_version=list(version),
                tensorrt_root=str(root), cuda_root=str(cuda),
                binding_file=str(Path(trt.__file__).resolve()), binding_wheel_sha256=sha256(wheel),
                gpu=gpu.info(), loaded_libraries=[dict(path=p, sha256=sha256(p)) for p in sorted(paths)],
                selected_environment={k: os.environ.get(k) for k in (
                    'CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','CUDA_MODULE_LOADING')},
                compatibility='Engine is device/platform/TensorRT-specific; no cross-platform or version compatibility promised')
    info['nvcc']=subprocess.check_output([str(cuda/'bin/nvcc'),'--version'],text=True).strip()
    info['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version',
                                              '--format=csv,noheader'],text=True).strip()
    return gpu, info
