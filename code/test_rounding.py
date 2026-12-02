#!/usr/bin/env python3
"""Check that the memory-saving 4-bit rounding in quant_flips.py (bucketize, rows in chunks) gives the same output
as the first version (argmin over the E2M1 grid, whole tensor), on random matrices of the models' layer shapes.
Usage: python3 test_rounding.py   (run from the code/ folder; loads no model)"""
import torch
src = open('quant_flips.py').read().split('tok = AutoTokenizer')[0]
src = src.replace('MID, OUT = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000\nos.makedirs(OUT, exist_ok=True)\n', '')
src = src.replace('from transformers import AutoTokenizer, AutoModelForCausalLM\nfrom datasets import load_dataset\n', '')
g = {}; exec(src, g)
GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
def round_v1(x):
    s = torch.sign(x); a = x.abs().clamp(max=6.0)
    return s * GRID[(a.unsqueeze(-1) - GRID).abs().argmin(-1)]
def nvfp4_v1(w):
    o, i = w.shape; gscale = w.abs().max().clamp(min=1e-12) / (448.0 * 6.0); b = w.reshape(o, i // 16, 16)
    bs = (b.abs().amax(-1, keepdim=True) / 6.0 / gscale).to(torch.float8_e4m3fn).to(torch.float32) * gscale
    bs = torch.where(bs == 0, torch.ones_like(bs), bs); return (round_v1(b / bs) * bs).reshape(o, i)
def mxfp4_v1(w):
    o, i = w.shape; b = w.reshape(o, i // 32, 32); amax = b.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    sc = torch.pow(2.0, torch.floor(torch.log2(amax)) - 2); return (round_v1(b / sc) * sc).reshape(o, i)
def int4_v1(w, gs=128):
    o, i = w.shape; b = w.reshape(o, i // gs, gs); sc = (b.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-12)
    return ((b / sc).round().clamp(-8, 7) * sc).reshape(o, i)
V1 = {'nvfp4': nvfp4_v1, 'mxfp4': mxfp4_v1, 'int4': int4_v1}
torch.manual_seed(0); ok = True
for shape in [(2048, 11008), (11008, 2048), (256, 2048), (1536, 8960)]:
    w = (torch.randn(*shape) * 0.02).bfloat16().float(); w[3, :] = 0
    for k, f in V1.items():
        same = torch.equal(f(w), g['QUANT'][k](w)); ok &= same; print(shape, k, 'identical' if same else 'DIFFERENT')
print('ALL IDENTICAL' if ok else 'MISMATCH')
