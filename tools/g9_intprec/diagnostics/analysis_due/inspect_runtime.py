"""Inspect the existing W4A8 engine; no build or campaign is performed."""
import csv
import collections
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'artifacts/g9_intprec/native/analysis_due'
MODEL = Path('/data1/luojx/g7_models/resnet50')
sys.path.insert(0, str(ROOT / 'tools/g7_prep'))
sys.path.insert(0, str(ROOT / 'tools/g9_intprec'))
from build_g7_int8_engine import CudaRuntime
from build_intprec_engine import quantize, pack
try:
    import tensorrt as trt
except ModuleNotFoundError:
    import tensorrt_bindings as trt


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Allocator(trt.IGpuAllocator):
    def __init__(self, cuda):
        super().__init__()
        self.cuda = cuda
        self.entries = {}
        self.by_pointer = {}

    def allocate(self, size, alignment, flags):
        if not size:
            return 0
        pointer = self.cuda.malloc(int(size))
        name = f'trt-internal-{len(self.entries)}'
        self.entries[name] = {'pointer': pointer, 'size_bytes': int(size), 'active': True}
        self.by_pointer[pointer] = name
        return pointer

    def deallocate(self, pointer):
        if pointer in self.by_pointer:
            name = self.by_pointer.pop(pointer)
            self.cuda.free(pointer)
            self.entries[name]['active'] = False
        return True

    def free(self, pointer):
        self.deallocate(pointer)


class Runtime:
    def __init__(self):
        self.build = json.loads((MODEL / 'w4a8_engine_summary.json').read_text())
        self.blob = (MODEL / 'w4a8.engine').read_bytes()
        assert digest(self.blob) == self.build['engine_sha256']
        plugin = ROOT / 'artifacts/g9_intprec/libm2d_packed_weight.so'
        assert digest(plugin.read_bytes()) == self.build['build_identity_source']['plugin_sha256']
        ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, '')
        self.cuda = CudaRuntime()
        self.allocator = Allocator(self.cuda)
        self.runtime = trt.Runtime(self.logger)
        self.runtime.gpu_allocator = self.allocator
        self.engine = self.runtime.deserialize_cuda_engine(self.blob)
        self.context = self.engine.create_execution_context()
        # Four workloads now share this directory. Select the original W4
        # evidence by workload and engine identity, never filesystem order.
        bootstraps = [p.parent / 'g1_5_allocations.csv'
                      for p in (ROOT / 'artifacts/g9_intprec/native/bootstrap').glob('run_*/summary.json')
                      if (s := json.loads(p.read_text()))['workload'] == 'g9n_imagenet1k_resnet50_w4a8'
                      and s['engine_sha256'] == digest(self.blob)]
        assert len(bootstraps) == 1, bootstraps
        bootstrap = bootstraps[0]
        with bootstrap.open() as f:
            expected = {r['allocation_id']: int(r['size_bytes']) for r in csv.DictReader(f)
                        if r['allocation_id'].startswith('trt-internal-')}
        actual = {k: v['size_bytes'] for k, v in self.allocator.entries.items() if v['active']}
        # TensorRT attaches plugin contexts in a process-dependent order.
        # Plugin IDs cannot be copied between processes: identify contents
        # by full hashes below and map campaign IDs from logged clean bytes.
        assert collections.Counter(actual.values()) == collections.Counter(expected.values()), (actual, expected)
        self.pristine = {}
        self.pointers = {}
        for name, entry in self.allocator.entries.items():
            if not entry['active']:
                continue
            buf = np.zeros(entry['size_bytes'], np.uint8)
            self.cuda.copy_device_to_host(buf, entry['pointer'])
            self.pristine[name] = buf
            self.pointers[name] = entry['pointer']
        self.bindings = [self.cuda.malloc(602112), self.cuda.malloc(4), self.cuda.malloc(4)]
        for name, ptr in zip(['data', 'prob', 'index'], self.bindings):
            self.pointers[f'trt-binding-{name}-gpu-0'] = ptr
        self.dirty = set()

    def restore(self):
        for name in self.dirty:
            self.cuda.copy_host_to_device(self.pointers[name], self.pristine[name])
        self.dirty.clear()

    def infer(self, image, faults=()):
        self.restore()
        buffers = {}
        output_faults = []
        for site in faults:
            name = site['allocation_id']
            if name.startswith(('trt-binding-prob', 'trt-binding-index')):
                if site.get('source') == 'dram':
                    output_faults.append(site)
                continue
            if name not in buffers:
                buffers[name] = (image.view(np.uint8).reshape(-1).copy() if name.startswith('trt-binding-data')
                                 else self.pristine[name].copy())
            buffers[name][int(site['byte_offset'])] ^= np.uint8(1 << int(site['bit_in_byte']))
        self.cuda.copy_host_to_device(self.bindings[0], image)
        for name, buf in buffers.items():
            self.cuda.copy_host_to_device(self.pointers[name], buf)
            if name in self.pristine:
                self.dirty.add(name)
        assert self.context.execute_v2(self.bindings)
        probability = np.zeros(1, np.float32)
        prediction = np.zeros(1, np.int32)
        self.cuda.copy_device_to_host(probability, self.bindings[1])
        self.cuda.copy_device_to_host(prediction, self.bindings[2])
        for site in output_faults:
            buf = probability.view(np.uint8) if site['allocation_id'].startswith('trt-binding-prob') else prediction.view(np.uint8)
            buf[int(site['byte_offset'])] ^= np.uint8(1 << int(site['bit_in_byte']))
        p, y = float(probability[0]), int(prediction[0])
        return {'valid': bool(np.isfinite(p) and 0 <= y < 1000),
                'probability': p if np.isfinite(p) else str(p), 'prediction': y}


def inspect(runtime):
    graph = onnx.load(str(MODEL / 'model_qdq.onnx')).graph
    assert digest((MODEL / 'model_qdq.onnx').read_bytes()) == runtime.build['build_identity_source']['onnx_sha256']
    inits = {n.name: n for n in graph.initializer}
    producers = {o: n for n in graph.node for o in n.output}
    keep = set(runtime.build['kept_int8_layers'])
    candidates = {}
    for node in graph.node:
        if node.op_type not in ('Conv', 'Gemm', 'MatMul') or node.name in keep:
            continue
        dq = producers[node.input[1]]
        assert dq.op_type == 'DequantizeLinear'
        qn = producers[dq.input[0]]
        assert qn.op_type == 'QuantizeLinear'
        w = numpy_helper.to_array(inits[qn.input[0]]).astype(np.float32)
        if node.op_type == 'Gemm':
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if not attrs.get('transB', 0):
                w = w.T
            w = np.ascontiguousarray(w[:, :, None, None])
        elif node.op_type == 'MatMul':
            w = np.ascontiguousarray(w.T[:, :, None, None])
        q, scales, group = quantize(w, 4, 128, 'mse')
        packed = pack(q, 4)
        offset = (scales.nbytes + 255) // 256 * 256
        buf = np.zeros(offset + packed.nbytes, np.uint8)
        buf[:scales.nbytes] = scales.view(np.uint8)
        buf[offset:] = packed
        candidates[digest(buf)] = {'layer': node.name, 'shape': list(w.shape), 'group': group,
                                   'scale_bytes': scales.nbytes, 'packed_offset': offset,
                                   'packed_bytes': packed.nbytes, 'buffer_bytes': buf.nbytes,
                                   'scale_min': float(scales.min()), 'scale_max': float(scales.max())}
    layout = {}
    for name, buf in runtime.pristine.items():
        match = candidates.get(digest(buf))
        if match is not None:
            layout[name] = dict(match, clean_buffer_sha256=digest(buf))
    assert len(layout) == runtime.build['surgery']['weights'] == 31, len(layout)
    return {'engine_sha256': runtime.build['engine_sha256'], 'allocations': layout,
            'scale_bytes': sum(v['scale_bytes'] for v in layout.values()),
            'packed_bytes': sum(v['packed_bytes'] for v in layout.values()),
            'scope': 'Exact ONNX-quantized buffer hashes matched to the runtime IGpuAllocator buffers.'}


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    runtime = Runtime()
    layout = inspect(runtime)
    (OUT / 'runtime_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    np.savez(OUT / 'clean_buffers.npz', **{k: v for k, v in runtime.pristine.items()
                                         if k in layout['allocations']})
    print(json.dumps({k: v for k, v in layout.items() if k != 'allocations'}, indent=2), flush=True)
    print('Matched all 31 plugin buffers by full content SHA256.', flush=True)
