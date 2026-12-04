"""Plot training and validation loss from a Trainer log_history.

Run:  python src/plot_loss.py outputs/qwen2.5-1.5b-lora/log_history.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss(history: list[dict], out: Path, steps_per_epoch: int | None = None, best_step: int | None = None):
    tr = [(h["step"], h["loss"]) for h in history if "loss" in h and "eval_loss" not in h]
    ev = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    # the last eval entry is the re-evaluation of the best checkpoint; drop duplicates by step
    ev = list(dict(ev).items())
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    if tr:
        ax.plot(*zip(*tr), label="train loss", color="#2a6fdb", linewidth=1.6)
    if ev:
        ax.plot(*zip(*ev), label="validation loss", color="#e8590c", linewidth=1.6, marker="o", markersize=3)
    if steps_per_epoch:
        last = max([s for s, _ in tr + ev], default=0)
        for e in range(1, int(last // steps_per_epoch) + 1):
            ax.axvline(e * steps_per_epoch, color="#999", linestyle=":", linewidth=1)
            ax.text(e * steps_per_epoch, ax.get_ylim()[1], f" epoch {e}", va="top", fontsize=8, color="#666")
    if best_step:
        ax.axvline(best_step, color="#2b8a3e", linestyle="--", linewidth=1, label=f"best checkpoint (step {best_step})")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("cross-entropy loss (assistant tokens, log scale)")
    ax.set_title("Qwen2.5-1.5B-Instruct LoRA: training vs validation loss")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    log = Path(sys.argv[1])
    summary = log.parent / "training_summary.json"
    spe = best = None
    if summary.exists():
        s = json.loads(summary.read_text())
        # derive from the steps actually run (the summary of the reported run says 89;
        # the Trainer really ran 88 per epoch: 355 batches // 4 accumulation)
        spe = round(s["results"]["global_steps"] / s["hyperparameters"]["epochs"])
        ck = s["results"].get("best_checkpoint") or ""
        best = int(ck.rstrip("/").split("-")[-1]) if ck else None
    root = Path(__file__).resolve().parents[1]
    plot_loss(json.loads(log.read_text()), root / "results" / "loss_curve.png", spe, best)
