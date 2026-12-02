#!/usr/bin/env python3
"""Snapshot OpenRouter's public model list and every model's endpoint list.
No API key, no model call. Usage: census.py OUTDIR"""
import json, sys, time, hashlib, os, urllib.request, datetime
out = sys.argv[1]; os.makedirs(os.path.join(out, 'endpoints'), exist_ok=True)
log = open(os.path.join(out, 'fetch_log.jsonl'), 'a')
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')
def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'endpoint-census/0.1'})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read()
        except Exception as e:
            err = e; time.sleep(2 ** i)
    return None, repr(err).encode()
t0 = now(); st, body = get('https://openrouter.ai/api/v1/models')
open(os.path.join(out, 'models.json'), 'wb').write(body)
log.write(json.dumps({'ts': t0, 'url': '/api/v1/models', 'status': st, 'sha256': hashlib.sha256(body).hexdigest()}) + '\n')
ids = [m['id'] for m in json.loads(body)['data']]
print(len(ids), 'models', flush=True)
for i, mid in enumerate(ids):
    ts = now(); st, body = get(f'https://openrouter.ai/api/v1/models/{mid}/endpoints')
    fn = mid.replace('/', '__').replace(':', '_') + '.json'
    open(os.path.join(out, 'endpoints', fn), 'wb').write(body)
    log.write(json.dumps({'ts': ts, 'model_id': mid, 'status': st, 'file': fn, 'sha256': hashlib.sha256(body).hexdigest()}) + '\n'); log.flush()
    time.sleep(0.25)
    if i % 50 == 0: print(i, mid, st, flush=True)
print('done', now())
