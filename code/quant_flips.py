#!/usr/bin/env python3
"""Same weights, different precision: how many multiple-choice answers change?
Weight-only round-to-nearest emulation of FP8 (E4M3, per output channel),
NVFP4 (E2M1, blocks of 16, FP8 E4M3 block scale + FP32 tensor scale) and
MXFP4 (E2M1, blocks of 32, power-of-two E8M0 block scale), plus INT4 (group 128, symmetric).
All Linear layers inside the transformer blocks are quantized; embeddings, lm_head and norms stay as released.
Usage: quant_flips.py MODEL_ID OUTDIR [N]"""
import sys, os, json, time, math, random, hashlib
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
torch.manual_seed(0); torch.set_num_threads(4)
MID, OUT = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
os.makedirs(OUT, exist_ok=True)
FP4_GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
FP4_MID = (FP4_GRID[1:] + FP4_GRID[:-1]) / 2   # 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5
def round_e2m1(x):  # x already scaled so |x| <= 6; nearest E2M1 value, ties to the smaller magnitude
    s = torch.sign(x); a = x.abs().clamp(max=6.0)
    # same result as (a.unsqueeze(-1) - FP4_GRID).abs().argmin(-1), without the 8x temporary tensor
    idx = torch.bucketize(a, FP4_MID, right=False)
    return s * FP4_GRID[idx]
def rowwise(f, w, rows=512):  # apply a per-row quantizer in chunks of rows to bound peak memory
    return torch.cat([f(w[r:r + rows]) for r in range(0, w.shape[0], rows)], 0)
def q_fp8(w):  # per-output-channel scale, E4M3 max 448
    amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    sc = amax / 448.0
    return (w / sc).to(torch.float8_e4m3fn).to(torch.float32) * sc
def q_nvfp4(w):
    o, i = w.shape; assert i % 16 == 0
    g_amax = w.abs().max().clamp(min=1e-12)
    gscale = g_amax / (448.0 * 6.0)              # FP32 per-tensor scale
    b = w.reshape(o, i // 16, 16)
    bamax = b.abs().amax(-1, keepdim=True)
    bscale = (bamax / 6.0 / gscale).to(torch.float8_e4m3fn).to(torch.float32) * gscale  # FP8 block scale
    bscale = torch.where(bscale == 0, torch.ones_like(bscale), bscale)
    return (round_e2m1(b / bscale) * bscale).reshape(o, i)
def q_mxfp4(w):
    o, i = w.shape; assert i % 32 == 0
    b = w.reshape(o, i // 32, 32)
    bamax = b.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    sc = torch.pow(2.0, torch.floor(torch.log2(bamax)) - 2)  # OCP MX: shared exp = floor(log2 amax) - emax(E2M1)=2
    return (round_e2m1(b / sc) * sc).reshape(o, i)
def q_int4(w, g=128):
    o, i = w.shape; assert i % g == 0
    b = w.reshape(o, i // g, g)
    sc = (b.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-12)
    return ((b / sc).round().clamp(-8, 7) * sc).reshape(o, i)
def q_nvfp4_chunked(w):  # the FP32 tensor scale must come from the whole tensor, so compute it first
    gscale = w.abs().max().clamp(min=1e-12) / (448.0 * 6.0)
    def f(c):
        o, i = c.shape; b = c.reshape(o, i // 16, 16)
        bscale = (b.abs().amax(-1, keepdim=True) / 6.0 / gscale).to(torch.float8_e4m3fn).to(torch.float32) * gscale
        bscale = torch.where(bscale == 0, torch.ones_like(bscale), bscale)
        return (round_e2m1(b / bscale) * bscale).reshape(o, i)
    return rowwise(f, w)
QUANT = {'fp8': q_fp8, 'nvfp4': q_nvfp4_chunked, 'mxfp4': lambda w: rowwise(q_mxfp4, w), 'int4': lambda w: rowwise(q_int4, w)}

tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16)
model.eval()
ref_state = None  # filled below with the quantized layers' original weights only
# compute in bf16, as a bf16 server or a weight-only (W8A16 / W4A16) kernel does; quantized weights are dequantized to bf16
W_out = model.get_output_embeddings().weight
linear_names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and '.layers.' in n]
ref_state = {n + '.weight': model.get_submodule(n).weight.detach().clone() for n in linear_names}
print(MID, 'linear layers quantized:', len(linear_names), flush=True)

ds = load_dataset('cais/mmlu', 'all', split='test')
rng = random.Random(0); idx = sorted(rng.sample(range(len(ds)), N))
LET = ['A', 'B', 'C', 'D']
letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LET]
letter_ids_sp = [tok.encode(' ' + l, add_special_tokens=False)[-1] for l in LET]
def prompt(ex, style):
    sep = '. ' if style == 'dot' else ') '
    opts = '\n'.join(f'{LET[j]}{sep}{c}' for j, c in enumerate(ex['choices']))
    q = f"The following is a multiple choice question about {ex['subject'].replace('_', ' ')}.\n\n{ex['question']}\n{opts}\n\nAnswer with the letter only."
    msgs = [{'role': 'user', 'content': q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
prompts = {s: [prompt(ds[k], s) for k in idx] for s in ('dot', 'paren')}
@torch.no_grad()
def run(style):
    res = []
    t = time.time()
    for n, p in enumerate(prompts[style]):
        ids = tok(p, return_tensors='pt', add_special_tokens=False).input_ids
        h = model.model(input_ids=ids).last_hidden_state[0, -1].float()   # final-norm hidden state, last position
        lid = torch.tensor(letter_ids + letter_ids_sp)
        logits = W_out[lid].float() @ h                                    # letter logits in fp32 (no ties from bf16 rounding)
        sc = torch.maximum(logits[:4], logits[4:])
        pr = torch.softmax(sc, -1)
        res.append({'pred': int(sc.argmax()), 'p': [round(float(x), 5) for x in pr]})
        if n % 200 == 0: print(' ', n, f'{time.time()-t:.0f}s', flush=True)
    return res
def set_variant(name):
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in ref_state.items():
            sd[k].copy_(v)
        if name != 'bf16':
            for ln in linear_names:
                w = ref_state[ln + '.weight'].float()
                sd[ln + '.weight'].copy_(QUANT[name](w))
VARIANTS = [('bf16', 'dot'), ('bf16', 'paren'), ('fp8', 'dot'), ('nvfp4', 'dot'), ('mxfp4', 'dot'), ('int4', 'dot')]
gold = [ds[k]['answer'] for k in idx]
meta = {'compute': 'bf16 activations, quantized weights dequantized to bf16, letter logits in fp32', 'model': MID, 'n': N, 'mmlu_indices_sha256': hashlib.sha256(json.dumps(idx).encode()).hexdigest(), 'sample': 'random.Random(0).sample of cais/mmlu all/test', 'torch': torch.__version__}
results = {}
for vname, style in VARIANTS:
    key = f'{vname}-{style}'; fn = os.path.join(OUT, key + '.json')
    if os.path.exists(fn):
        results[key] = json.load(open(fn)); continue
    set_variant(vname); t = time.time(); r = run(style)
    acc = sum(x['pred'] == g for x, g in zip(r, gold)) / N
    results[key] = {'variant': vname, 'style': style, 'acc': acc, 'secs': round(time.time() - t), 'answers': r}
    json.dump(results[key], open(fn, 'w'))
    print(key, 'acc', round(acc, 4), f"{results[key]['secs']}s", flush=True)
json.dump({'meta': meta, 'gold': gold, 'idx': idx}, open(os.path.join(OUT, 'meta.json'), 'w'))
ref = results['bf16-dot']['answers']
summ = {}
for key, v in results.items():
    a = v['answers']
    flips = sum(x['pred'] != y['pred'] for x, y in zip(a, ref))
    c2w = sum(y['pred'] == g and x['pred'] != g for x, y, g in zip(a, ref, gold))
    w2c = sum(y['pred'] != g and x['pred'] == g for x, y, g in zip(a, ref, gold))
    summ[key] = {'acc': v['acc'], 'flips_vs_bf16': flips, 'right_to_wrong': c2w, 'wrong_to_right': w2c}
    print(f"{key:14s} acc {v['acc']:.3f}  flips {flips:4d}/{N}  right->wrong {c2w:3d}  wrong->right {w2c:3d}")
json.dump({'meta': meta, 'summary': summ}, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
