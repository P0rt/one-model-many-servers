#!/usr/bin/env python3
"""Status, label and endpoint churn between two full census snapshots (all listed model ids)."""
import json, sys, os
A, B = sys.argv[1], sys.argv[2]
def load(D):
    ids = [m['id'] for m in json.load(open(f'{D}/models.json'))['data']]
    out = {}
    for m in ids:
        fn = f"{D}/endpoints/{m.replace('/', '__').replace(':', '_')}.json"
        try: out[m] = {e['tag']: e for e in json.load(open(fn))['data']['endpoints']}
        except Exception: pass
    return out
a, b = load(A), load(B)
common = set(a) & set(b)
ea = sum(len(a[m]) for m in common)
st = [(m, t, a[m][t]['status'], b[m][t]['status']) for m in common for t in set(a[m]) & set(b[m]) if a[m][t]['status'] != b[m][t]['status']]
ql = [(m, t, a[m][t]['quantization'], b[m][t]['quantization']) for m in common for t in set(a[m]) & set(b[m]) if a[m][t]['quantization'] != b[m][t]['quantization']]
gone = [(m, t) for m in common for t in set(a[m]) - set(b[m])]
new = [(m, t) for m in common for t in set(b[m]) - set(a[m])]
res = dict(a=os.path.basename(A), b=os.path.basename(B), models_common=len(common), models_only_a=sorted(set(a) - set(b)), models_only_b=sorted(set(b) - set(a)),
           endpoints_a=ea, status_changes=len(st), to_nonzero=sum(1 for x in st if x[2] == 0), to_zero=sum(1 for x in st if x[3] == 0),
           label_changes=ql, endpoints_gone=gone, endpoints_new=new, status_detail=st)
print(json.dumps({k: v for k, v in res.items() if k != 'status_detail'}, indent=1))
json.dump(res, open(f"{B}/churn_vs_{os.path.basename(A)}.json", 'w'), indent=1)
