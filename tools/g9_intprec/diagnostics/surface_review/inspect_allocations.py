"""Read-only allocation/content audit of an existing integer engine."""
import argparse
import csv
import ctypes
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools/g7_prep'))
from build_g7_int8_engine import CudaRuntime, preprocess_image, INTERPOLATION_CV
sys.path.insert(0, str(ROOT / 'tools/g9_intprec'))
from build_intprec_engine import quantize, pack
try:
    import tensorrt as trt
except ModuleNotFoundError:
    import tensorrt_bindings as trt


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


class Allocator(trt.IGpuAllocator):
    def __init__(self, cuda):
        super().__init__()
        self.cuda, self.phase, self.entries, self.by_pointer = cuda, 'deserialize_engine', {}, {}

    def allocate(self, size, alignment, flags):
        if not size:
            return 0
        pointer = self.cuda.malloc(int(size))
        name = f'trt-internal-{len(self.entries)}'
        self.entries[name] = dict(pointer=pointer, size_bytes=int(size), active=True, phase=self.phase)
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


def weight_candidates(md, precision):
    build = json.loads((md / f'{precision}_engine_summary.json').read_text())
    graph = onnx.load(str(md / 'model_qdq.onnx')).graph
    inits = {n.name: n for n in graph.initializer}
    producers = {o: n for n in graph.node for o in n.output}
    candidates = []
    for node in graph.node:
        if node.op_type not in ('Conv', 'Gemm', 'MatMul') or node.name in build['kept_int8_layers']:
            continue
        dq = producers.get(node.input[1])
        if dq is None or dq.op_type != 'DequantizeLinear':
            continue
        qn = producers.get(dq.input[0])
        if qn is None or qn.op_type != 'QuantizeLinear' or qn.input[0] not in inits:
            continue
        w = numpy_helper.to_array(inits[qn.input[0]]).astype(np.float32)
        if node.op_type == 'Gemm':
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if not attrs.get('transB', 0):
                w = w.T
            w = np.ascontiguousarray(w[:, :, None, None])
        elif node.op_type == 'MatMul':
            w = np.ascontiguousarray(w.T[:, :, None, None])
        bits = build['weight_bits']
        q, scales, group = quantize(w, bits, 128 if bits == 4 else 0, 'mse' if bits == 4 else 'max')
        packed = pack(q, bits)
        offset = (scales.nbytes + 255) // 256 * 256
        candidates.append(dict(layer=node.name, shape=list(w.shape), bits=bits, group=group,
                               scale_bytes=scales.nbytes, packed_offset=offset, packed_bytes=packed.nbytes,
                               buffer_bytes=offset+packed.nbytes, scale_sha256=sha(scales), packed_sha256=sha(packed)))
    assert len(candidates) == build['surgery']['weights'], (len(candidates), build['surgery'])
    return candidates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('precision')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--verify-packed', action='store_true')
    args = parser.parse_args()
    md = Path('/data1/luojx/g7_models') / args.model
    engine_path = args.engine or md / ('clean.engine' if args.precision == 'int8' else f'{args.precision}.engine')
    args.output.mkdir(parents=True, exist_ok=True)
    candidates = weight_candidates(md, args.precision) if args.verify_packed else []
    plugin = ROOT / 'artifacts/g9_intprec/libm2d_packed_weight.so'
    ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, '')
    cuda = CudaRuntime()
    allocator = Allocator(cuda)
    runtime = trt.Runtime(logger)
    runtime.gpu_allocator = allocator
    blob = engine_path.read_bytes()
    engine = runtime.deserialize_cuda_engine(blob)
    allocator.phase = 'create_execution_context'
    context = engine.create_execution_context()
    buffers = {}
    entries = {k: v for k, v in allocator.entries.items() if v['active']}
    last_id = list(entries)[-1]
    for name, row in entries.items():
        a = np.zeros(row['size_bytes'], np.uint8)
        cuda.copy_device_to_host(a, row['pointer'])
        buffers[name] = a
        if int(name.rsplit('-', 1)[1]) < 4:
            (args.output / f'{name}_before.bin').write_bytes(a.tobytes())
    bindings = [cuda.malloc(602112), cuda.malloc(4), cuda.malloc(4)]
    with Path('/data1/luojx/datasets/imagenet1k/splits/g7_eval_10000_perclass10.csv').open() as f:
        samples = list(csv.DictReader(f))[:args.samples]
    meta = json.loads((md / 'model_meta.json').read_text())
    mean, std = (np.array(meta[k], np.float32).reshape(1, 1, 3) for k in ('mean', 'std'))
    predictions = []
    for sample in samples:
        x = preprocess_image(sample['path'], mean, std, INTERPOLATION_CV[meta['interpolation']],
                             int(224 / float(meta['crop_pct'])))
        cuda.copy_host_to_device(bindings[0], x)
        assert context.execute_v2(bindings)
        p, c = np.zeros(1, np.float32), np.zeros(1, np.int32)
        cuda.copy_device_to_host(p, bindings[1])
        cuda.copy_device_to_host(c, bindings[2])
        assert np.isfinite(p[0]) and 0 <= c[0] < 1000
        predictions.append(dict(probability=float(p[0]), prediction=int(c[0])))
    records = []
    for name, row in entries.items():
        a = np.zeros(row['size_bytes'], np.uint8)
        cuda.copy_device_to_host(a, row['pointer'])
        record = dict(allocation_id=name, size_bytes=row['size_bytes'], phase=row['phase'],
                      before_sha256=sha(buffers[name]), after_sha256=sha(a),
                      changed_bytes=int(np.count_nonzero(a != buffers[name])))
        matches = [c for c in candidates if c['buffer_bytes'] == len(a)
                   and c['scale_sha256'] == sha(a[:c['scale_bytes']])
                   and c['packed_sha256'] == sha(a[c['packed_offset']:])]
        if matches:
            assert len(matches) == 1
            record['packed_weight'] = matches[0]
        records.append(record)
        if int(name.rsplit('-', 1)[1]) < 4 or name == last_id:
            (args.output / f'{name}_after.bin').write_bytes(a.tobytes())
    binding_bytes = 602120
    result = dict(engine_path=str(engine_path), engine_sha256=sha(blob), plugin_sha256=sha(plugin.read_bytes()),
                  model=args.model, precision=args.precision, allocations=records, binding_bytes=binding_bytes,
                  resident_bytes=sum(r['size_bytes'] for r in records) + binding_bytes,
                  samples=len(samples), predictions=predictions, status='PASS', fault_injection=False)
    if args.verify_packed:
        assert sum('packed_weight' in r for r in records) == len(candidates)
        result['verified_packed_allocations'] = len(candidates)
    (args.output / 'allocations.json').write_text(json.dumps(result, indent=2) + '\n')
    print(args.model, args.precision, 'R=', result['resident_bytes'], flush=True)
    for row in records:
        print(row['allocation_id'], row['size_bytes'], row['phase'], 'changed=', row['changed_bytes'], flush=True)
    for pointer in bindings:
        cuda.free(pointer)


if __name__ == '__main__':
    main()
