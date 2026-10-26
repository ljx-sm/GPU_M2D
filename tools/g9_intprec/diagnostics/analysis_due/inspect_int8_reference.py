"""Look for the INT8 head's per-channel coefficients in its clean runtime blob."""
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
from inspect_runtime import ROOT, OUT, MODEL, CudaRuntime, Allocator, trt, digest

cuda = CudaRuntime()
allocator = Allocator(cuda)
logger = trt.Logger(trt.Logger.ERROR)
trt.init_libnvinfer_plugins(logger, '')
runtime = trt.Runtime(logger)
runtime.gpu_allocator = allocator
engine = runtime.deserialize_cuda_engine((MODEL / 'clean.engine').read_bytes())
context = engine.create_execution_context()
entry = allocator.entries['trt-internal-0']
buf = np.zeros(entry['size_bytes'], np.uint8)
cuda.copy_device_to_host(buf, entry['pointer'])
np.save(OUT / 'int8_clean_blob.npy', buf)
graph = onnx.load(str(MODEL / 'model_qdq.onnx')).graph
inits = {n.name: n for n in graph.initializer}
s = numpy_helper.to_array(inits['classifier.fc.weight_scale'])
floats = buf[:len(buf)//4*4].view('<f4')
found = []
with np.errstate(all='ignore'):
    for stride in (1, 2, 4):
        a, b = floats[:-stride], floats[stride:]
        ratio = b / a
        hits = np.flatnonzero(np.isfinite(a) & (a > 0) & (np.abs(ratio - s[1]/s[0]) < 1e-5))
        for start in hits:
            if start + (len(s)-1)*stride >= len(floats):
                continue
            block = floats[start:start+len(s)*stride:stride]
            multiplier = block[0] / s[0]
            error = np.max(np.abs(block - s*multiplier) / np.maximum(np.abs(s*multiplier), 1e-30))
            if error < 1e-5:
                found.append({'byte_offset': int(start)*4, 'stride_bytes': stride*4,
                              'count': len(s), 'multiplier': float(multiplier), 'max_relative_error': float(error)})
result = {'engine_sha256': digest((MODEL / 'clean.engine').read_bytes()),
          'blob_bytes': len(buf), 'onnx_head_scale_count': len(s),
          'onnx_head_scale_min': float(s.min()), 'onnx_head_scale_max': float(s.max()),
          'runtime_coefficient_matches': found}
(OUT / 'int8_reference_layout.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
