"""Exact 12/16-bit tiled BF16 weight storage for the Qwen4 DeltaNet projections."""
import argparse
from collections import Counter
import ctypes
import json
from pathlib import Path
import statistics
import numpy as np
import torch


def manifest(path):
    refs = {}
    for f in path.glob('*.safetensors'):
        with f.open('rb') as fp:
            n = int.from_bytes(fp.read(8), 'little')
            for key, tensor in json.loads(fp.read(n)).items():
                if 'language_model.layers.' in key and '.linear_attn.' in key and key.endswith('.weight'):
                    layer, suffix = key.split('.layers.')[1].split('.linear_attn.')
                    if suffix.startswith(('in_proj_', 'out_proj')):
                        assert tensor['dtype'] == 'BF16'
                        refs[int(layer), suffix] = (f, 8+n+tensor['data_offsets'][0], tuple(tensor['shape']))
    return refs


def read(ref):
    f, offset, shape = ref
    return np.memmap(f, dtype='<u2', mode='r', offset=offset, shape=shape)


def encode(w):
    tiles = w.reshape(-1, 128)
    e = ((tiles >> 7) & 255).astype('uint8')
    low = (((tiles >> 8) & 128) | (tiles & 127)).astype('uint8')
    base = e.min(1)
    literal = e.max(1) - base > 15
    lengths = 1 + literal.astype('uint32')
    offsets = np.cumsum(lengths, dtype='uint32') - lengths
    assert offsets[-1] < 2**23
    header = (offsets << 9) | (literal.astype('uint32') << 8) | base
    exps = np.empty((int(lengths.sum()), 64), dtype='uint8')
    delta = e[~literal] - base[~literal, None]
    exps[offsets[~literal]] = delta[:, ::2] | (delta[:, 1::2] << 4)
    exps[offsets[literal]] = e[literal, :64]
    exps[offsets[literal]+1] = e[literal, 64:]
    # Decode the emitted streams using only their headers; compare every bit.
    read_off = header >> 9
    raw = (header & 256) != 0
    unpack = np.empty_like(e)
    codes = exps[read_off[~raw]]
    origins = (header[~raw] & 255).astype('uint8')[:, None]
    unpack[~raw, ::2] = (codes & 15) + origins
    unpack[~raw, 1::2] = (codes >> 4) + origins
    unpack[raw, :64] = exps[read_off[raw]]
    unpack[raw, 64:] = exps[read_off[raw]+1]
    bits = ((low.astype('uint16') & 128) << 8) | (unpack.astype('uint16') << 7) | (low & 127)
    assert np.array_equal(bits, tiles)
    return low, exps, header, int(literal.sum())


def device(array):
    return torch.from_numpy(array.copy()).cuda()


class Projection:
    def __init__(self, w, lib, layer, name, matched=False):
        original=w
        if matched:
            n,k=w.shape
            w=np.ascontiguousarray(w.reshape(n//8,8,k//128,8,16).transpose(0,2,1,4,3)).reshape(n,k)
            restored=w.reshape(n//8,k//128,8,16,8).transpose(0,2,1,4,3).reshape(n,k)
            assert np.array_equal(restored,original)
        lo, exp, hdr, literal = encode(w)
        self.stats = dict(layer=layer, matrix=name, shape=list(w.shape), raw_bytes=w.nbytes,
                          packed_bytes=lo.nbytes+exp.nbytes+hdr.nbytes, literal_tiles=literal)
        self.d = device(original).view(torch.bfloat16)
        self.layout = device(w).view(torch.bfloat16) if matched else self.d
        self.tactics = (64,128,256) if matched else (1,2,4,8)
        self.planes = [device(a) for a in (lo, exp, hdr)]
        self.x = torch.randn(1, w.shape[1], device='cuda', dtype=torch.bfloat16)
        self.y = torch.empty(1, w.shape[0], device='cuda', dtype=torch.bfloat16)
        self.launch = lib.run
        self.ptrs = [v.data_ptr() for v in (self.layout, *self.planes, self.x, self.y)]

    def run(self, method):
        if method == 'native':
            from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
            return bf16_gemm_dispatch(self.x, self.d, None)
        kind, warps = method.split('-')
        status = self.launch(kind=='packed', int(warps), *self.ptrs, *self.d.shape,
                             torch.cuda.current_stream().cuda_stream)
        assert status == 0, status
        return self.y


def audit(proj, layer):
    # Test vectors are probes, not a capture of live DeltaNet activations.
    counts = Counter()
    for i in range(12):
        proj.x.normal_() if i else proj.x.zero_()
        ref = proj.run('native')
        counts['output_elements'] += ref.numel()
        for warps in proj.tactics:
            dense = proj.run(f'dense-{warps}').clone()
            packed = proj.run(f'packed-{warps}')
            assert torch.equal(dense.view(torch.int16), packed.view(torch.int16))
            counts[f'native_bit_mismatch_{warps}'] += int((packed.view(torch.int16)!=ref.view(torch.int16)).sum())
    return dict(counts)


def screen_audit(proj):
    # Optimistic test in FP64: adding a finite-precision guard could only widen the enclosure.
    # Row chunks keep peak allocations small.
    h = torch.randn(32, proj.d.shape[1], device='cuda', dtype=torch.bfloat16).double()
    hnorm = torch.linalg.vector_norm(h, dim=1)
    certified = total = 0
    for w0 in proj.d.split(256):
        w = w0.double()
        scale = w.abs().amax(1).clamp_min(1.e-30)/127
        approx = (w/scale[:,None]).round().clamp(-127,127)*scale[:,None]
        radius = torch.linalg.vector_norm(w-approx,dim=1)[:,None]*hnorm
        center = approx @ h.T
        same = (center-radius).bfloat16().view(torch.int16) == (center+radius).bfloat16().view(torch.int16)
        certified += int(same.sum()); total += same.numel()
    return dict(certified=certified, tested=total)


def measure(ops):
    methods = ['native'] + [f'{s}-{w}' for s in ('dense','packed') for w in ops[0].tactics]
    graphs = {}
    for m in methods:
        for op in ops:
            op.run(m)
        torch.cuda.synchronize()
        graphs[m] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[m]):
            for op in ops:
                op.run(m)
    results = {m:[] for m in methods}
    for iteration in range(9):
        order = methods[iteration:] + methods[:iteration]
        for m in order:
            begin,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            graphs[m].replay()
            begin.record()
            for _ in range(5):
                graphs[m].replay()
            end.record();end.synchronize()
            results[m].append(begin.elapsed_time(end)/5)
    return results


def main():
    args = argparse.ArgumentParser()
    args.add_argument('checkpoint',type=Path)
    args.add_argument('output',type=Path)
    args.add_argument('--layers',type=int,nargs='+')
    args.add_argument('--preserve',action='store_true')
    a=args.parse_args()
    torch.manual_seed(234)
    refs=manifest(a.checkpoint)
    layers=sorted({k[0] for k in refs}) if a.layers is None else a.layers
    lib=ctypes.CDLL(str(Path(__file__).with_name('matched.so' if a.preserve else 'codec.so')))
    lib.run.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6+[ctypes.c_int]*2+[ctypes.c_void_p]
    ops=[]; audits={}; screens={}
    for layer in layers:
        for name,parts in [('input',['in_proj_qkv','in_proj_z','in_proj_b','in_proj_a']),('output',['out_proj'])]:
            if a.preserve and name!='input':
                continue
            w=np.concatenate([read(refs[layer,p+'.weight']) for p in parts])
            op=Projection(w,lib,layer,name,a.preserve)
            if a.preserve or layer in (0,20,38):
                audits[f'{layer}-{name}']=audit(op,layer)
            if layer==20:
                screens[name]=screen_audit(op)
            ops.append(op)
        print('loaded',layer,flush=True)
    t=measure(ops)
    result=dict(preserve=a.preserve,device=torch.cuda.get_device_name(),pytorch=torch.__version__,layers=layers,
                matrices=[op.stats for op in ops],parity=audits,screen=screens,ms=t)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print({k:statistics.median(v) for k,v in t.items()},flush=True)


if __name__=='__main__':
    main()
