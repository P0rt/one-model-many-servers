#!/usr/bin/env python3
"""Compare endpoint lists of the same models between an older snapshot dir (files <id>.json) and the census."""
import json, sys, os, collections
OLD, NEW = sys.argv[1], sys.argv[2]
res = {'models_compared': 0, 'tags_removed': [], 'tags_added': [], 'quant_changed_same_provider': [], 'status_changed': [], 'unchanged_models': 0}
for fn in sorted(os.listdir(OLD)):
    if not fn.endswith('.json'): continue
    newfn = os.path.join(NEW, 'endpoints', fn)
    if not os.path.exists(newfn):
        res.setdefault('not_in_new', []).append(fn); continue
    o = json.load(open(os.path.join(OLD, fn)))['data']; n = json.load(open(newfn))['data']
    mid = o['id']; res['models_compared'] += 1
    ot = {e['tag']: e for e in o['endpoints']}; nt = {e['tag']: e for e in n['endpoints']}
    rem = sorted(set(ot) - set(nt)); add = sorted(set(nt) - set(ot))
    for t in rem: res['tags_removed'].append((mid, t, ot[t]['provider_name'], ot[t]['quantization']))
    for t in add: res['tags_added'].append((mid, t, nt[t]['provider_name'], nt[t]['quantization'], nt[t]['status']))
    for t in set(ot) & set(nt):
        if ot[t]['quantization'] != nt[t]['quantization']:
            res['quant_changed_same_provider'].append((mid, t, ot[t]['quantization'], nt[t]['quantization']))
        if ot[t]['status'] != nt[t]['status']:
            res['status_changed'].append((mid, t, ot[t]['status'], nt[t]['status']))
    if not rem and not add and all(ot[t]['quantization'] == nt[t]['quantization'] and ot[t]['status'] == nt[t]['status'] for t in ot):
        res['unchanged_models'] += 1
    # same provider_name, different tag (relabel)
    op = collections.defaultdict(set); np_ = collections.defaultdict(set)
    for e in o['endpoints']: op[e['provider_name']].add((e['tag'], e['quantization']))
    for e in n['endpoints']: np_[e['provider_name']].add((e['tag'], e['quantization']))
    for p in set(op) & set(np_):
        if op[p] != np_[p]:
            res.setdefault('provider_entries_changed', []).append((mid, p, sorted(op[p]), sorted(np_[p])))
res['n_removed'] = len(res['tags_removed']); res['n_added'] = len(res['tags_added'])
res['n_old_endpoints'] = sum(len(json.load(open(os.path.join(OLD, f)))['data']['endpoints']) for f in os.listdir(OLD) if f.endswith('.json') and os.path.exists(os.path.join(NEW,'endpoints',f)))
json.dump(res, open(os.path.join(NEW, 'diff_vs_' + os.path.basename(OLD.rstrip('/')) + '.json'), 'w'), indent=1)
for k, v in res.items():
    if isinstance(v, list):
        print(f'{k}: {len(v)}'); [print('   ', x) for x in v]
    else: print(k, v)
