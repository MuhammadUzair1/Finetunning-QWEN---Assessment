"""Part C - generate answers for all 200 test items with the base model and
the fine-tuned model, using the same prompt and the same decoding settings.

Run:  python src/predict.py --adapter outputs/qwen2.5-1.5b-lora/adapter
Out:  predictions.jsonl   {"id", "base", "finetuned"}  (raw, unedited outputs)
      results/generation_config.json

Both models get the identical chat prompt: the test row's `instruction` as
the user message, with the tokenizer's default system prompt (the same format
used in training). The base model is the same weights with the LoRA adapter
switched off (`disable_adapter()`), so the only difference between the two
runs is the adapter.

Decoding is greedy (do_sample=False) with repetition_penalty=1.0. Qwen's
default generation_config samples (temperature 0.7, top_p 0.8, repetition
penalty 1.05); we override it so results are deterministic and the penalty
does not distort repeated digits in JSON or arithmetic.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, SEED, read_jsonl, write_jsonl

GEN_KWARGS = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                  repetition_penalty=1.0, max_new_tokens=256)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--adapter", default=str(ROOT / "outputs/qwen2.5-1.5b-lora/adapter"))
    p.add_argument("--test", default=str(ROOT / "test.jsonl"))
    p.add_argument("--out", default=str(ROOT / "predictions.jsonl"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="only for smoke tests")
    return p.parse_args()


@torch.no_grad()
def generate(model, tok, prompts, batch_size):
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, **GEN_KWARGS, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        print(f"  {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outs


def main():
    a = parse_args()
    set_seed(SEED)
    cuda = torch.cuda.is_available()
    dtype = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported()
             else torch.float16 if cuda else torch.float32)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"                     # required for batched generation
    test = read_jsonl(a.test)
    if a.limit:
        test = test[: a.limit]
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["instruction"]}],
                                       tokenize=False, add_generation_prompt=True) for r in test]

    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, a.adapter).to("cuda" if cuda else "cpu").eval()

    timings = {}
    t0 = time.time()
    print("base model (adapter disabled):")
    with model.disable_adapter():
        base_out = generate(model, tok, prompts, a.batch_size)
    timings["base_seconds"] = round(time.time() - t0, 1)
    t0 = time.time()
    print("fine-tuned model:")
    ft_out = generate(model, tok, prompts, a.batch_size)
    timings["finetuned_seconds"] = round(time.time() - t0, 1)

    write_jsonl(a.out, [{"id": r["id"], "base": b, "finetuned": f}
                        for r, b, f in zip(test, base_out, ft_out)])
    cfg = {"model": a.model, "adapter": a.adapter, "dtype": str(dtype), "batch_size": a.batch_size,
           "padding_side": "left", "prompt": "test instruction as the only user message; default Qwen system prompt",
           "generation": {k: v for k, v in GEN_KWARGS.items()}, "timings": timings,
           "gpu": torch.cuda.get_device_name(0) if cuda else "none (CPU)"}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "generation_config.json").write_text(json.dumps(cfg, indent=2))
    print(f"wrote {len(test)} predictions to {a.out}")


if __name__ == "__main__":
    main()
