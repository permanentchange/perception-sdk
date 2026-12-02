"""Small checked CUDA Runtime binding for offline Engine tests only."""

import ctypes as C
from pathlib import Path


class CUDA:
    def __init__(self, root, device):
        self.lib = C.CDLL(str(Path(root)/'lib64/libcudart.so.12'))
        signatures = {
            'cudaGetErrorString': ([C.c_int], C.c_char_p),
            'cudaSetDevice': ([C.c_int], C.c_int),
            'cudaGetDeviceCount': ([C.POINTER(C.c_int)], C.c_int),
            'cudaRuntimeGetVersion': ([C.POINTER(C.c_int)], C.c_int),
            'cudaDriverGetVersion': ([C.POINTER(C.c_int)], C.c_int),
            'cudaDeviceGetAttribute': ([C.POINTER(C.c_int), C.c_int, C.c_int], C.c_int),
            'cudaMalloc': ([C.POINTER(C.c_void_p), C.c_size_t], C.c_int),
            'cudaFree': ([C.c_void_p], C.c_int),
            'cudaMemcpyAsync': ([C.c_void_p,C.c_void_p,C.c_size_t,C.c_int,C.c_void_p], C.c_int),
            'cudaStreamCreateWithFlags': ([C.POINTER(C.c_void_p),C.c_uint], C.c_int),
            'cudaStreamSynchronize': ([C.c_void_p], C.c_int),
            'cudaStreamDestroy': ([C.c_void_p], C.c_int),
            'cudaEventCreate': ([C.POINTER(C.c_void_p)], C.c_int),
            'cudaEventRecord': ([C.c_void_p,C.c_void_p], C.c_int),
            'cudaEventSynchronize': ([C.c_void_p], C.c_int),
            'cudaEventElapsedTime': ([C.POINTER(C.c_float),C.c_void_p,C.c_void_p], C.c_int),
            'cudaEventDestroy': ([C.c_void_p], C.c_int)}
        for name, (args, result) in signatures.items():
            function = getattr(self.lib,name)
            function.argtypes, function.restype = args,result
        self.device = device
        self.call('cudaSetDevice',device)

    def call(self, name, *args):
        status = getattr(self.lib,name)(*args)
        if status:
            raise RuntimeError('%s: CUDA %d %s' % (name,status,self.lib.cudaGetErrorString(status).decode()))

    def info(self):
        driver = C.CDLL('libcuda.so.1')
        driver.cuInit.argtypes = [C.c_uint]
        driver.cuDeviceGetName.argtypes = [C.c_char_p,C.c_int,C.c_int]
        driver.cuInit(0)
        name = C.create_string_buffer(256)
        if driver.cuDeviceGetName(name,256,self.device):
            raise RuntimeError('cuDeviceGetName failed')
        values = {}
        for name_key, function, extra in (
                ('cuda_runtime_version','cudaRuntimeGetVersion',()),
                ('cuda_driver_api_version','cudaDriverGetVersion',()),
                ('compute_major','cudaDeviceGetAttribute',(75,self.device)),
                ('compute_minor','cudaDeviceGetAttribute',(76,self.device))):
            value = C.c_int()
            self.call(function,C.byref(value),*extra)
            values[name_key] = value.value
        return dict(device_id=self.device,name=name.value.decode(),**values)

    def malloc(self, size):
        pointer = C.c_void_p()
        self.call('cudaMalloc',C.byref(pointer),max(size,1))
        return pointer

    def stream(self):
        pointer = C.c_void_p()
        self.call('cudaStreamCreateWithFlags',C.byref(pointer),1)
        return pointer

    def event(self):
        pointer = C.c_void_p()
        self.call('cudaEventCreate',C.byref(pointer))
        return pointer
