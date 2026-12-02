# One model name, many servers: data and code

Data and code behind the post "My Preregistration Named a bf16 Server. Six Days Later Its Label Said Unknown".

Nothing here calls a model through an API. The census reads OpenRouter's public endpoint lists, which need no key. The flip experiment runs open models locally on CPU.

## Census of OpenRouter endpoints

`code/census.py OUTDIR` saves `GET /api/v1/models` and, for every listed model id, `GET /api/v1/models/{id}/endpoints`, with a fetch log that has the UTC time and SHA-256 of every response. One pass over 469 ids takes about four minutes.

Snapshots (in `data/census/`, one `.tar.gz` per start time, UTC; each holds `models.json`, `endpoints/`, `fetch_log.jsonl` and the analysis files):

- `2026-12-01T1627Z.tar.gz`: 469 model ids, 1,337 endpoints (the post's main count; the Gemma 4 31B list in it was read at 16:30)
- `2026-12-01T1730Z.tar.gz`: 469 ids, 1,337 endpoints, with `churn_vs_2026-12-01T1627Z.json`
- `2026-12-01T1828Z.tar.gz`: 470 ids, 1,339 endpoints, with `churn_vs_2026-12-01T1730Z.json`

- `code/analyze_census.py DIR` gives the counts used in the post (base ids without `:free` and `:batch`; labels; parameter support; context windows).
- `code/census_loop.sh` takes three more snapshots, about an hour apart (the 17:30 and 18:28 ones).
- `code/churn.py DIR_A DIR_B` compares two full snapshots: status changes, label changes, endpoints gone and new.
- `code/diff_snapshots.py OLD NEW` compares a folder of single endpoint lists (the November 25 lists) with a full snapshot.

`data/nov25_lists/` holds the endpoint lists of 41 model ids as saved on November 25, 2026 (14:20 to 14:24 UTC) for a preregistered study, and `models_list_2026-11-25.json`, the model list fetched at 14:18:53 UTC. Five of the 41 ids are dated ids that point to another model; the post counts the other 36. `data/dec1_readings/` holds the lists of 16 of those models read again at 09:43 (`0943/`) and 11:35 UTC (`1135/endpoint_lists/`) on December 1, with their read logs and SHA-256 sums. These are OpenRouter API responses, copied unchanged.

OpenRouter's own count of October 20, 2026 is quoted from its post "LLM Quantization: What fp8 and fp4 Do to Quality and Price" (November 11, 2026); its raw list is not public.

## Flip experiment

`code/quant_flips.py MODEL_ID OUTDIR 1000` loads a model's released bf16 weights from Hugging Face, answers 1,000 MMLU test questions (`cais/mmlu`, config `all`, `random.Random(0).sample` of the test split) zero-shot through the model's chat template, and takes the letter A to D with the highest logit. It repeats this for six variants:

| Variant | What changes |
|---|---|
| `bf16-dot` | reference: released weights, options written "A. ..." |
| `bf16-paren` | control: same weights, options written "A) ..." |
| `fp8-dot` | weights rounded to fp8 E4M3, one scale per output channel (max 448) |
| `nvfp4-dot` | E2M1 values in blocks of 16, an fp8 E4M3 block scale and an fp32 tensor scale |
| `mxfp4-dot` | E2M1 values in blocks of 32, a power-of-two (E8M0) block scale, values above 6 clamped |
| `int4-dot` | symmetric int4, groups of 128, scale = max / 7 |

All quantization is weight-only round-to-nearest with no calibration, on every linear layer inside the transformer blocks. Embeddings, the output head and norms keep their released values. Activations are computed in bf16, as a weight-only (W8A16 or W4A16) kernel does after dequantizing; the four letter logits are computed in fp32 from the final hidden state, so there are no ties. Every run is deterministic.

`code/flip_stats.py OUTDIR` prints, for each variant against `bf16-dot`: accuracy; answers changed (any letter differs), with a Wilson 95% interval; flips as Dutta et al. (NeurIPS 2024) define them, right to wrong plus wrong to right, also with a Wilson interval; an exact McNemar p-value for the accuracy change; and how many changed answers the bf16 model had given with at least 90% probability on its top letter. `code/make_tables.py data/experiment` prints the two tables of the post from the `stats.json` files.

Results are in `data/experiment/<model>/`: one JSON per variant with every answer and its four probabilities, `meta.json` (question indices and gold answers), `summary.json` (its `flips_vs_bf16` counts every changed letter, the post's "answers changed") and `stats.json`.

Models: `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct` and `Qwen/Qwen2.5-3B-Instruct` (folders `qwen2.5-1.5b`, `smollm2-1.7b`, `qwen2.5-3b`).

Environment: Python 3.13, torch 2.15.0 (CPU), transformers 5.24.1, datasets 5.2.0, on 4 vCPUs (Intel Xeon with AMX). One variant of a 1.5B model takes about six minutes.

The 3B run ran out of memory at its first 4-bit variant. I then rewrote the 4-bit rounding in `quant_flips.py` to use less memory (`torch.bucketize` on the midpoints of the E2M1 grid, and rows in chunks) and resumed the run from its saved variants. On random matrices of the models' layer shapes, the new code gives bit-identical output to the first version, which produced the other results (`code/test_rounding.py` repeats that check).

This is an emulation. It is not any provider's kernel, calibration or activation format, and it says nothing about how a particular OpenRouter endpoint behaves.

## License

Code: MIT (see `LICENSE`). The endpoint lists are OpenRouter API responses; MMLU and the models keep their own licenses.
