#!/usr/bin/env python3
import json, sys, collections, statistics
D = sys.argv[1]
models = json.load(open(f'{D}/models.json'))['data']
ids = [m['id'] for m in models if ':' not in m['id']]   # base ids only; :batch and :free are separate listings
eps = {m: json.load(open(f"{D}/endpoints/{m.replace('/', '__').replace(':', '_')}.json"))['data']['endpoints'] for m in ids}
allE = [e for m in ids for e in eps[m]]
out = {}
out['base_models'] = len(ids); out['endpoints'] = len(allE)
nE = collections.Counter(len(eps[m]) for m in ids)
out['endpoints_per_model'] = dict(sorted(nE.items()))
multi = [m for m in ids if len(eps[m]) >= 2]
out['models_with_2plus_endpoints'] = len(multi)
out['models_with_5plus_endpoints'] = sum(len(eps[m]) >= 5 for m in ids)
out['max_endpoints'] = max((len(eps[m]), m) for m in ids)
q = collections.Counter(e['quantization'] for e in allE)
out['quant_labels_all_endpoints'] = q.most_common()
qm = collections.Counter(e['quantization'] for m in multi for e in eps[m])
out['quant_labels_multi_endpoint_models'] = qm.most_common()
# models whose endpoints carry 2+ distinct known precision labels
known = lambda e: e['quantization'] not in ('unknown', None)
mixed = {m: sorted({e['quantization'] for e in eps[m] if known(e)}) for m in multi}
mixed2 = {m: v for m, v in mixed.items() if len(v) >= 2}
out['models_2plus_known_labels'] = len(mixed2)
out['models_with_any_unknown_and_any_known'] = sum(any(known(e) for e in eps[m]) and any(not known(e) for e in eps[m]) for m in multi)
out['models_with_fp4_or_int4_and_16bit'] = sorted(m for m, v in mixed.items() if (set(v) & {'fp4','int4'}) and (set(v) & {'bf16','fp16'}))
out['label_sets_top'] = collections.Counter(tuple(v) for v in mixed2.values()).most_common(10)
# providers per model (distinct provider_name)
out['open_weight_like'] = None
# parameter support disagreement among endpoints of the same model
PARAMS = ['seed', 'top_k', 'min_p', 'temperature', 'logprobs', 'top_logprobs', 'response_format', 'structured_outputs', 'tools', 'repetition_penalty', 'reasoning']
dis = {}
for p in PARAMS:
    has = [m for m in multi if any(p in (e['supported_parameters'] or []) for e in eps[m])]
    split = [m for m in has if not all(p in (e['supported_parameters'] or []) for e in eps[m])]
    dis[p] = {'models_where_some_endpoint_supports': len(has), 'of_which_some_endpoint_does_not': len(split)}
out['param_disagreement_multi'] = dis
ep_support = {p: sum(p in (e['supported_parameters'] or []) for e in allE) for p in PARAMS}
out['endpoints_supporting_param'] = ep_support
# context length and price spread
ctx_split = [m for m in multi if len({e['context_length'] for e in eps[m]}) > 1]
out['multi_models_ctx_differs'] = len(ctx_split)
ratios = []
for m in multi:
    ps = [float(e['pricing']['completion']) for e in eps[m] if float(e['pricing']['completion']) > 0]
    if len(ps) >= 2: ratios.append((max(ps) / min(ps), m))
ratios.sort(reverse=True)
out['completion_price_ratio_median'] = statistics.median(r for r, _ in ratios) if ratios else None
out['completion_price_ratio_top5'] = [(round(r, 1), m) for r, m in ratios[:5]]
out['status_counts'] = collections.Counter(e['status'] for e in allE).most_common()
out['tags_with_quant_in_tag_but_field_differs'] = [(e['model_id'], e['tag'], e['quantization']) for e in allE if '/' in (e['tag'] or '') and any(x in e['tag'].split('/') for x in ['fp4','fp8','bf16','fp16','int4','int8','fp6']) and e['quantization'] not in e['tag'].split('/')]
json.dump(out, open(f'{D}/analysis.json', 'w'), indent=1, default=str)
for k, v in out.items(): print(k, ':', v)
