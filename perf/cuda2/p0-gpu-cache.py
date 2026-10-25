#!/usr/bin/env python3
"""Read CUDA device0 L2 cache capacity using the installed driver API."""
import ctypes
import json
lib = ctypes.CDLL('libcuda.so.1')
lib.cuInit.argtypes = [ctypes.c_uint]
lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
for function in (lib.cuInit, lib.cuDeviceGet, lib.cuDeviceGetAttribute):
    function.restype = ctypes.c_int
def checked(result):
    if result:
        raise RuntimeError(f'CUDA driver status {result}')
checked(lib.cuInit(0))
device = ctypes.c_int()
checked(lib.cuDeviceGet(ctypes.byref(device), 0))
size = ctypes.c_int()
# Verified in installed CUDA13.3 cuda.h: CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE=38.
checked(lib.cuDeviceGetAttribute(ctypes.byref(size), 38, device.value))
print(json.dumps({'device_ordinal':0,'l2_cache_bytes':size.value,
                  'source':'cuDeviceGetAttribute, installed CUDA13.3 attribute38'},indent=2))
