#!/usr/bin/env python3
"""Paired statistics for the flip experiment, each variant against bf16-dot:
accuracy; answers changed (any letter differs) with a Wilson 95% CI; flips as Dutta et al. (NeurIPS 2024) define them
(right to wrong plus wrong to right, so wrong-to-wrong changes are left out) with a Wilson 95% CI;
an exact McNemar p-value for the accuracy change; changed answers among confident ones (bf16 top probability >= 0.9)."""
import json, sys, os, math
D = sys.argv[1]
meta = json.load(open(os.path.join(D, 'meta.json'))); gold = meta['gold']; N = len(gold)
def load(k): return json.load(open(os.path.join(D, k + '.json')))
ref = load('bf16-dot')['answers']
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return ((c - h)/d, (c + h)/d)
def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(0, k+1)) / 2**n
    return min(1.0, 2*p)
rows = {}
conf = [i for i in range(N) if max(ref[i]['p']) >= 0.9]
for k in ['bf16-dot', 'bf16-paren', 'fp8-dot', 'nvfp4-dot', 'mxfp4-dot', 'int4-dot']:
    fn = os.path.join(D, k + '.json')
    if not os.path.exists(fn): continue
    a = load(k)['answers']
    acc = sum(a[i]['pred'] == gold[i] for i in range(N)) / N
    flips = sum(a[i]['pred'] != ref[i]['pred'] for i in range(N))
    r2w = sum(ref[i]['pred'] == gold[i] and a[i]['pred'] != gold[i] for i in range(N))
    w2r = sum(ref[i]['pred'] != gold[i] and a[i]['pred'] == gold[i] for i in range(N))
    cflips = sum(a[i]['pred'] != ref[i]['pred'] for i in conf)  # confident answers that changed
    lo, hi = wilson(flips, N)
    df = r2w + w2r; dlo, dhi = wilson(df, N)
    rows[k] = dict(acc=round(acc, 4), answers_changed=flips, changed_rate=round(flips/N, 4), changed_ci95=[round(lo, 4), round(hi, 4)],
                   dutta_flips=df, dutta_flip_rate=round(df/N, 4), dutta_flip_ci95=[round(dlo, 4), round(dhi, 4)],
                   right_to_wrong=r2w, wrong_to_right=w2r, mcnemar_p=round(mcnemar(r2w, w2r), 4),
                   confident_n=len(conf), confident_changed=cflips)
    print(f"{k:11s} acc {acc:.3f}  changed {flips:3d}/{N} ({flips/N:.1%}, CI {lo:.1%}-{hi:.1%})  flips {df:3d} ({df/N:.1%}, CI {dlo:.1%}-{dhi:.1%})  R->W {r2w:3d} W->R {w2r:3d} McNemar p {mcnemar(r2w,w2r):.4f}  confident changed {cflips}/{len(conf)}")
json.dump(rows, open(os.path.join(D, 'stats.json'), 'w'), indent=1)
