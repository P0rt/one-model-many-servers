#!/usr/bin/env python3
"""Print the experiment tables of the post from <dir>/<model>/stats.json, written by flip_stats.py.
Usage: make_tables.py [DIR]  (default data/experiment)"""
import json, os, sys
B = sys.argv[1] if len(sys.argv) > 1 else 'data/experiment'
M = [('qwen2.5-1.5b', 'Qwen2.5 1.5B'), ('smollm2-1.7b', 'SmolLM2 1.7B'), ('qwen2.5-3b', 'Qwen2.5 3B')]
M = [(d, n) for d, n in M if os.path.exists(f'{B}/{d}/stats.json')]
S = {d: json.load(open(f'{B}/{d}/stats.json')) for d, _ in M}
V = [('bf16-dot', 'bf16 (reference)'), ('bf16-paren', 'bf16, "A)" control'), ('fp8-dot', 'fp8'),
     ('nvfp4-dot', 'NVFP4'), ('mxfp4-dot', 'MXFP4'), ('int4-dot', 'int4')]
pct = lambda x: f"{100*x:.1f}%"
print('| Variant | ' + ' | '.join(n for _, n in M) + ' |'); print('|---' * (len(M) + 1) + '|')
for k, lab in V:
    print(f'| {lab} | ' + ' | '.join(pct(S[d][k]['acc']) for d, _ in M) + ' |')
print()
print('| Variant | ' + ' | '.join(n for _, n in M) + ' |'); print('|---' * (len(M) + 1) + '|')
for k, lab in V[1:]:
    print(f'| {lab} | ' + ' | '.join(f"{pct(S[d][k]['changed_rate'])} ({pct(S[d][k]['dutta_flip_rate'])})" for d, _ in M) + ' |')
print()
for d, n in M:
    s = S[d]
    print(n, 'confident', s['bf16-dot']['confident_n'], {k: s[k]['confident_changed'] for k, _ in V[1:]},
          'p', {k: s[k]['mcnemar_p'] for k, _ in V[1:]}, 'R->W/W->R', {k: (s[k]['right_to_wrong'], s[k]['wrong_to_right']) for k, _ in V[1:]},
          'CI changed', {k: s[k]['changed_ci95'] for k, _ in V[1:]})
