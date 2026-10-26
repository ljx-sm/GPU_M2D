"""Compare an INT8 head coefficient exponent flip on the W4A8 example image."""
import csv
import json
from pathlib import Path
import numpy as np
from inspect_runtime import ROOT, OUT, MODEL, CudaRuntime, Allocator, trt
from build_g7_int8_engine import preprocess_image, INTERPOLATION_CV

cuda = CudaRuntime()
allocator = Allocator(cuda)
logger = trt.Logger(trt.Logger.ERROR)
trt.init_libnvinfer_plugins(logger, '')
runtime = trt.Runtime(logger)
runtime.gpu_allocator = allocator
engine = runtime.deserialize_cuda_engine((MODEL / 'clean.engine').read_bytes())
context = engine.create_execution_context()
bindings = [cuda.malloc(602112), cuda.malloc(4), cuda.malloc(4)]
pointer = allocator.entries['trt-internal-0']['pointer']
buf = np.zeros(allocator.entries['trt-internal-0']['size_bytes'], np.uint8)
cuda.copy_device_to_host(buf, pointer)
reference = json.loads((OUT / 'int8_reference_layout.json').read_text())['runtime_coefficient_matches'][0]
meta = json.loads((MODEL / 'model_meta.json').read_text())
with Path('/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv').open() as f:
    dataset = list(csv.DictReader(f))
image = preprocess_image(dataset[9113]['path'], np.array(meta['mean'], np.float32).reshape(1,1,3),
                         np.array(meta['std'], np.float32).reshape(1,1,3), INTERPOLATION_CV[meta['interpolation']],
                         int(224 / float(meta['crop_pct'])))
cuda.copy_host_to_device(bindings[0], image)

def infer():
    assert context.execute_v2(bindings)
    p, c = np.zeros(1, np.float32), np.zeros(1, np.int32)
    cuda.copy_device_to_host(p, bindings[1])
    cuda.copy_device_to_host(c, bindings[2])
    return {'valid': bool(np.isfinite(p[0]) and 0 <= c[0] < 1000),
            'probability': float(p[0]) if np.isfinite(p[0]) else str(p[0]), 'prediction': int(c[0])}

result = {'image': 9113, 'output_channel': 839, 'clean': infer()}
offset = reference['byte_offset'] + 4 * 839 + 3
original = np.array([buf[offset]], np.uint8)
cuda.copy_host_to_device(pointer + offset, original ^ np.uint8(64))
result['head_coefficient_bit30_only'] = infer()
cuda.copy_host_to_device(pointer + offset, original)
result['restored'] = infer()
assert result['clean'] == result['restored']
inspector = engine.create_engine_inspector()
info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
result['head_layers'] = [layer for layer in info['Layers']
                         if '/fc/' in (layer.get('Name', '') if isinstance(layer, dict) else str(layer))]
(OUT / 'int8_coefficient_replay.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
