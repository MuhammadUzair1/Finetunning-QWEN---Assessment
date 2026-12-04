"""Part B - LoRA fine-tuning of Qwen2.5-1.5B-Instruct on the cleaned data.

Run (Colab/Kaggle GPU):  python src/train.py
Smoke test (CPU):        python src/train.py --model Qwen/Qwen2.5-0.5B-Instruct --max-steps 2 --out outputs/smoke

Writes to --out (default outputs/qwen2.5-1.5b-lora):
  adapter/                 best LoRA adapter (lowest validation loss)
  log_history.json         every logged train/eval loss
  training_summary.json    hyperparameters, library versions, GPU, peak memory, time
and results/loss_curve.png.

Design notes
  * Loss only on the assistant reply: prompt tokens (system + user) get
    label -100, so the model learns to answer, not to copy the prompts.
    The <|im_end|> token is part of the target, so the model learns to stop.
  * The chat text is built by the tokenizer's own template. The script
    checks it matches the `text` field written by clean.py.
  * One fixed seed (42) for data order, LoRA initialisation and dropout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

# Must be set before torch initialises CUDA: avoids fragmentation OOMs on a 15 GB T4
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import transformers
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)

import peft
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, SEED, read_jsonl
from plot_loss import plot_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--train", default=str(ROOT / "data/train.jsonl"))
    p.add_argument("--val", default=str(ROOT / "data/val.jsonl"))
    p.add_argument("--out", default=str(ROOT / "outputs/qwen2.5-1.5b-lora"))
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    # 4 x 4 = effective batch 16. The fp32 logits over Qwen's 151,936-token vocabulary
    # dominate memory (~0.9 GB per 8 x 190 tokens), so the per-device batch stays small.
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--grad-checkpointing", action="store_true", help="trade ~30%% speed for memory")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--eval-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=-1, help="only for smoke tests")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--base-fp32", action="store_true",
                   help="keep frozen base weights in fp32 (fallback if fp16 training gives NaN losses)")
    return p.parse_args()


class ChatSFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len):
        self.items = []
        self.n_truncated = 0
        for r in rows:
            full = tokenizer.apply_chat_template(r["messages"], tokenize=False)
            assert full == r["text"], f"chat template mismatch for {r['id']}"
            prompt = tokenizer.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
            assert full.startswith(prompt)
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            assert f_ids[: len(p_ids)] == p_ids, f"prompt is not a token prefix for {r['id']}"
            if len(f_ids) > max_len:
                self.n_truncated += 1
                f_ids = f_ids[:max_len]
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.items.append({"input_ids": f_ids, "labels": labels[: len(f_ids)]})
        self.lengths = [len(x["input_ids"]) for x in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def main():
    a = parse_args()
    print(f"train.py config: batch {a.batch_size} x accum {a.grad_accum}, epochs {a.epochs}, lr {a.lr}, "
          f"r {a.lora_r}, grad_ckpt {a.grad_checkpointing}, "
          f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}")
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    fp16 = cuda and not bf16
    # NOTE: recent PyTorch reports bf16 as supported on a T4 (sm_75) via software
    # emulation, so the reported run trained in emulated bf16 (correct but slow:
    # ~14 s/step). On a T4, `torch.cuda.get_device_capability()[0] >= 8` would be the
    # right test to choose native fp16 instead. Left unchanged so this file
    # reproduces the reported run exactly.
    dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32
    if a.base_fp32:
        dtype = torch.float32

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "right"
    train_rows, val_rows = read_jsonl(a.train), read_jsonl(a.val)
    train_ds = ChatSFTDataset(train_rows, tok, a.max_len)
    val_ds = ChatSFTDataset(val_rows, tok, a.max_len)
    print(f"train {len(train_ds)} rows, val {len(val_ds)} rows; "
          f"tokens per row min/median/max = {min(train_ds.lengths)}/"
          f"{sorted(train_ds.lengths)[len(train_ds) // 2]}/{max(train_ds.lengths)}; "
          f"truncated rows: {train_ds.n_truncated + val_ds.n_truncated}")

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    if a.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():          # LoRA weights in fp32 for stable mixed precision
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        prediction_loss_only=True,        # don't keep eval logits on the GPU (they caused the T4 OOM)
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=a.warmup_ratio,
        weight_decay=a.weight_decay,
        max_grad_norm=1.0,
        optim="adamw_torch",
        bf16=bf16,
        fp16=fp16,
        logging_strategy="steps",
        logging_steps=2 if a.max_steps > 0 else 5,
        eval_strategy="steps",
        eval_steps=a.eval_steps,
        save_strategy="steps",
        save_steps=a.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=a.seed,
        data_seed=a.seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=PadCollator(tok.pad_token_id))

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    result = trainer.train()
    train_seconds = time.time() - t0
    final_eval = trainer.evaluate()       # evaluates the best checkpoint (load_best_model_at_end)

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    history = trainer.state.log_history
    (out / "log_history.json").write_text(json.dumps(history, indent=2))

    # same formula as the Trainer: optimizer steps = batches per epoch // accumulation
    steps_per_epoch = max(math.ceil(len(train_ds) / a.batch_size) // a.grad_accum, 1)
    summary = {
        "base_model": a.model,
        "method": "LoRA (PEFT), loss on assistant tokens only",
        "hyperparameters": {
            "lora_r": a.lora_r, "lora_alpha": a.lora_alpha, "lora_dropout": a.lora_dropout,
            "target_modules": sorted(lora_cfg.target_modules),
            "learning_rate": a.lr, "lr_scheduler": "cosine", "warmup_ratio": a.warmup_ratio,
            "epochs": a.epochs, "max_steps": a.max_steps, "per_device_batch_size": a.batch_size,
            "gradient_accumulation": a.grad_accum, "effective_batch_size": a.batch_size * a.grad_accum,
            "max_len": a.max_len, "weight_decay": a.weight_decay, "max_grad_norm": 1.0,
            "optimizer": "adamw_torch", "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
            "gradient_checkpointing": a.grad_checkpointing, "base_fp32": a.base_fp32,
            "seed": a.seed, "eval_every_steps": a.eval_steps,
            "checkpoint_selection": "lowest validation loss",
        },
        "data": {"train_rows": len(train_ds), "val_rows": len(val_ds),
                 "max_tokens_per_row": max(train_ds.lengths + val_ds.lengths),
                 "truncated_rows": train_ds.n_truncated + val_ds.n_truncated,
                 "steps_per_epoch": steps_per_epoch},
        "params": {"trainable": trainable, "total": total},
        "results": {
            "global_steps": result.global_step,
            "train_loss_mean": result.training_loss,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_val_loss": trainer.state.best_metric,
            "final_eval": final_eval,
        },
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if cuda else "none (CPU)",
            "gpu_total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if cuda else None,
            "peak_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
            "peak_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None,
            "train_time_seconds": round(train_seconds, 1),
        },
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__,
                     "cuda": torch.version.cuda},
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2))
    plot_loss(history, ROOT / "results" / "loss_curve.png", steps_per_epoch=steps_per_epoch,
              best_step=_step_of(trainer.state.best_model_checkpoint))
    print(json.dumps(summary, indent=2))


def _step_of(ckpt):
    try:
        return int(str(ckpt).rstrip("/").split("-")[-1])
    except (ValueError, AttributeError):
        return None


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
