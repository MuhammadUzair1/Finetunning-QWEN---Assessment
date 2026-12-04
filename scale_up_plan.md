# Part D: Scale-up plan for GLM-5.3-Flash (MoE, ~321B total / 18B active)

**Goal.** Teach the production model the four support tasks (intent, extraction, tool_call, math) without losing its general skills, then serve it again as a **W4A16 build on vLLM on 4×H100**. The data pipeline stays the same as in the 1.5B experiment. The only big changes are the model's size and the step that brings it back to production.

## 1. Data (same pipeline, larger scale)
- Reuse `clean.py`: the rule-based checkers, the order of steps, the removed/fixed/masked ledger and test decontamination. At scale, use MinHash-LSH to find near-duplicates and an NER-based PII scrubber in addition to the regexes.
- Decontaminate against **every** evaluation set used as a release gate, not only the task test set.
- Mix in **10–30 % general instruction and tool-use data** (replay). The production model serves more than these four tasks, so narrow fine-tuning must not cause it to forget the rest. Keep each task's prompt format exactly as it is used in production.

## 2. Hardware and training method
| Option | Memory needed | Hardware | Decision |
| --- | --- | --- | --- |
| Full fine-tune (BF16 + Adam) | ~16 B/param → **~5 TB** | 64+ H100 | No: far too much for narrow tasks, and the most risk of forgetting |
| **LoRA on a frozen BF16 base** | 642 GB of weights + small adapter/optimizer + activations | **2 nodes × 8×H100 (1.28 TB)** or 1 node × 8×H200 (1.13 TB) | **Chosen** |
| QLoRA (NF4 base) | ~180 GB | 1 node × 8×H100 (or the 4×H100 serving box) | Use for quick hyperparameter sweeps only |

- **Where the adapters go:** attention projections and the *shared* expert. **Freeze the router and the routed experts.** Changing the router shifts expert load and can break the load balance the model was trained with. Adapters on hundreds of routed experts also make the adapter huge while most experts see few tokens. If quality falls short, add LoRA to the top-k most-used experts, found by profiling routing on the task data.
- **Framework:** Megatron-style expert parallelism (EP=8) across the GPUs in each node and FSDP/ZeRO-3 across nodes (e.g. ms-swift, LLaMA-Factory or Megatron-Bridge). Use sequence packing, BF16 and gradient checkpointing.
- **Starting hyperparameters** (scaled from the 1.5B run): r=16–32, alpha=2r, LR 1e-4 (lower than the small model's 2e-4, because large models are more sensitive), cosine schedule, 3 % warmup, 2–3 epochs, and the checkpoint with the lowest validation loss. Same seed policy. Log the expert-load distribution as a training metric.

**Why not train QLoRA against the 4-bit serving weights?** The serving build is GPTQ/AWQ int4, not NF4. The adapter would be learned against a different quantization error. Merging it would still mean de-quantizing and re-quantizing, so we would pay the int4 error twice.

## 3. Quantization: back to W4A16
1. **Merge** the LoRA weights into the BF16 base. This is exact in BF16, and we store that checkpoint as the reference model.
2. **Quantize with the same recipe as the current production build** (llm-compressor GPTQ or AWQ, int4 weights, group size 128; router, embeddings, lm_head and norms stay 16-bit). Then the only change in production is the weights.
3. **Calibration set:** 512–1,024 sequences, about 50 % in-domain (cleaned training rows, never test rows) and 50 % general. **MoE caveat:** rarely routed experts get almost no calibration tokens, so their quantization statistics are poor. Use the MoE calibration mode that sends calibration data through every expert, or add samples until every expert has seen at least N tokens.
4. **Fast path for A/B testing:** vLLM can serve the LoRA adapter on top of the *existing* W4A16 base (multi-LoRA). That means no re-quantization, but there is a small mismatch between the training base and the serving base, plus some latency overhead. It's good for a quick canary; the merged and re-quantized model is the final release.

## 4. Checks before release (all must pass)
| Check | Pass condition |
| --- | --- |
| Task suite, strict exact match per task, with bootstrap CIs | W4A16 candidate ≥ current production + agreed margin; candidate ≥ BF16 merged model − 1 pt on each task |
| Format reliability | JSON-valid ≥ 99.5 %, tool names/arguments match the schema, `Answer:` line present |
| Quantization damage | KL divergence / Δperplexity of W4A16 vs BF16 on held-out data within the previous build's range; expert-load histogram unchanged |
| General abilities (no forgetting) | MMLU-Pro, GSM8K, IFEval, BFCL-style tool calling, multilingual spot checks: ≤ 1–2 pt drop vs production |
| Safety | Harmful-prompt refusal rate unchanged; over-refusal on benign support prompts not higher (we removed refusals from the training data) |
| Serving on 4×H100, vLLM, production config | Throughput, TTFT, p95 latency and KV-cache headroom within 5 % of the current build; guided-JSON decoding still works |
| Rollout | Shadow traffic → 5 % canary → 25 % → 100 %, with automatic rollback on JSON errors, escalation rate or CSAT; the previous build stays loaded |

## 5. Rough cost and time (H100 at about $3–4 per GPU-hour on demand)
- **Compute per training run.** LoRA costs about 4 × 18B active parameters per token. With 100k rows × 300 tokens × 3 epochs ≈ 90M tokens, that is ≈ 6.5e18 FLOPs. At a realistic 15–25 % MoE efficiency on 16 H100s, that's about 40 min of pure compute. Loading the 642 GB checkpoint, evaluating and saving bring it to **≈ 3–4 h per run → ≈ $200–250**. (Data the size of this task, about 0.4M tokens, takes minutes.)
- **Total compute:** 3–4 QLoRA sweeps (≈ $150) + 2 BF16 LoRA runs (≈ $500) + GPTQ quantization on 8×H100 (≈ 3 h, ≈ $100) + evaluation of the BF16 and W4A16 models (≈ $150–200) ≈ **$1–1.5k** in total, plus ~2 TB of fast storage for checkpoints.
- **Calendar time: about 1–1.5 weeks.** Data pipeline and decontamination: 2 days. Sweeps and the final training run: 2 days. Quantization and release checks: 1–2 days. Staged rollout: 2–3 days. Engineering time and the release checks cost more than the GPUs.

## 6. Serving memory check (why W4A16 fits on 4×H100)
| Item | Size |
| --- | --- |
| int4 weights: 321B × 0.5 byte | ≈ 160 GB |
| group-128 scales + 16-bit router / embeddings / lm_head / norms | ≈ 10–20 GB |
| **Total weights** | **≈ 175 GB of 320 GB** (TP=4, ~44 GB per GPU) |
| Left for KV cache, activations, CUDA graphs | ≈ 120–130 GB at `gpu_memory_utilization=0.9` |

The fine-tuned build has exactly the same shape as the current one (same recipe, same unquantized layers), so this budget, the vLLM configuration and the serving cost do not change. The BF16 merged checkpoint (642 GB) is used only offline for evaluation and as the source for quantization.

## 7. Main risks and how to handle them
| Risk | Mitigation |
| --- | --- |
| Narrow fine-tuning makes the model worse at general chat or tools (forgetting) | Replay data, low LR, LoRA on a few modules only; the general-benchmark release check |
| Quantization removes the gain (fine-tuned deltas are small next to the int4 error) | Compare BF16 and W4A16 on the task suite; if the gap is > 1 pt, try AWQ vs GPTQ, add in-domain calibration data, or keep the most sensitive layers in 16-bit |
| Expert collapse or imbalance after training | Frozen router; log expert load during training and compare it after quantization |
| Noisy labels at scale | The same checker-first cleaning; send rows the checkers can't parse to human review instead of auto-fixing them |
| Test contamination makes results look better than they are | Decontaminate against every gating set; keep a private held-out set that never enters any data pipeline |
