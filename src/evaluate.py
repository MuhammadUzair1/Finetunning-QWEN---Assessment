"""Part C - score predictions.jsonl against test.jsonl.

Run:  python src/evaluate.py [--predictions predictions.jsonl]
Out:  results/metrics.json, results/results_table.md, results/per_item_scores.csv,
      results/hand_check_sample.csv (30 stratified items for manual review),
      results/finetuned_errors.csv (every item the fine-tuned model got wrong)

Metric choice
-------------
Every task has one correct answer, so the primary metric is exact match
(accuracy) on the answer the task asks for:
  intent      the reply, stripped of surrounding whitespace, equals the label
  extraction  the reply parses as a JSON object equal to the reference
              (all four fields correct, types included: quantity is an int)
  tool_call   the reply parses as JSON equal to the reference (tool and arguments)
  math        the reply has an 'Answer: <number>' line and the number is
              within 0.01 of the reference answer (the working is not scored)
This is the "strict" score: the reply must follow the requested format.
We also report a "lenient" score that forgives format slips (a label inside
a sentence, JSON inside ``` fences, a final number without 'Answer:'), and
per-field accuracy for the JSON tasks. The gap between the two shows how much
of a model's error comes from format rather than understanding.
Overlap metrics such as BLEU/ROUGE are not used: they give partial credit to
a wrong order id or a wrong total, which is still a wrong answer.

Uncertainty
-----------
95% bootstrap confidence intervals (10,000 resamples of the 200 items,
seed 42) for each score and for the paired difference, plus an exact McNemar
test on the items where the two models disagree.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import INTENTS, ROOT, SEED, payload_text, read_jsonl

RESULTS = ROOT / "results"
MODELS = ("base", "finetuned")
N_BOOT = 10_000


# ------------------------------------------------------------------ parsing
def parse_json_strict(text: str):
    try:
        obj = json.loads(text.strip())
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_json_lenient(text: str):
    obj = parse_json_strict(text)
    if obj is not None:
        return obj
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
                break
        start = text.find("{", start + 1)
    return None


def num_equal(a, b, tol=0.01) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol + 1e-9
    except (TypeError, ValueError):
        return False


def values_equal(pred, ref) -> bool:
    """Exact equality, except numbers compare by value (5 == 5.0)."""
    if isinstance(ref, (int, float)) and not isinstance(ref, bool):
        return isinstance(pred, (int, float)) and not isinstance(pred, bool) and float(pred) == float(ref)
    if isinstance(ref, dict):
        return isinstance(pred, dict) and set(pred) == set(ref) and all(values_equal(pred[k], ref[k]) for k in ref)
    return pred == ref


def math_final(text: str, strict: bool):
    m = re.findall(r"^\s*Answer:\s*(-?[\d,]*\.?\d+)", text, re.M)
    if m:
        return m[-1].replace(",", "")
    if strict:
        return None
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


# ------------------------------------------------------------------ scoring
def score(task: str, pred: str, ref: str) -> dict:
    out = {"strict": False, "lenient": False, "valid_format": False, "fields": None}
    if task == "intent":
        p = pred.strip()
        out["valid_format"] = p in INTENTS
        out["strict"] = p == ref
        found = {i for i in INTENTS if re.search(rf"\b{i}\b", pred)}
        out["lenient"] = out["strict"] or found == {ref}
    elif task in ("extraction", "tool_call"):
        ref_obj = json.loads(ref)
        s, l = parse_json_strict(pred), parse_json_lenient(pred)
        out["valid_format"] = s is not None
        out["strict"] = s is not None and values_equal(s, ref_obj)
        out["lenient"] = l is not None and values_equal(l, ref_obj)
        if task == "extraction":
            out["fields"] = {k: (l is not None and k in l and values_equal(l[k], v)) for k, v in ref_obj.items()}
        else:
            args = (l or {}).get("arguments")
            out["fields"] = {"tool": l is not None and l.get("tool") == ref_obj["tool"],
                             "arguments": values_equal(args, ref_obj["arguments"])}
    elif task == "math":
        ref_ans = re.search(r"Answer:\s*(-?[\d.]+)", ref)[1]
        s, l = math_final(pred, True), math_final(pred, False)
        out["valid_format"] = s is not None
        out["strict"] = s is not None and num_equal(s, ref_ans)
        out["lenient"] = l is not None and num_equal(l, ref_ans)
    return out


# ------------------------------------------------------------- statistics
def bootstrap_ci(xs: list[float], rng: random.Random, n=N_BOOT) -> tuple[float, float]:
    if not xs:
        return (float("nan"), float("nan"))
    k = len(xs)
    stats = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value; b, c = discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


# ------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=str(ROOT / "predictions.jsonl"))
    ap.add_argument("--test", default=str(ROOT / "test.jsonl"))
    args = ap.parse_args()

    test = {r["id"]: r for r in read_jsonl(args.test)}
    preds = {r["id"]: r for r in read_jsonl(args.predictions)}
    missing = set(test) - set(preds)
    assert not missing, f"{len(missing)} test ids have no prediction, e.g. {sorted(missing)[:3]}"

    items = []
    for tid, t in test.items():
        row = {"id": tid, "task": t["task"]}
        for m in MODELS:
            sc = score(t["task"], preds[tid][m], t["reference"])
            row.update({f"{m}_{k}": v for k, v in sc.items()})
        items.append(row)

    rng = random.Random(SEED)
    tasks = sorted({i["task"] for i in items})
    metrics: dict = {"n_items": len(items), "by_task": {}, "overall": {}}

    def block(sub):
        res = {"n": len(sub)}
        for m in MODELS:
            for kind in ("strict", "lenient", "valid_format"):
                xs = [float(i[f"{m}_{kind}"]) for i in sub]
                res[f"{m}_{kind}"] = sum(xs) / len(xs)
                if kind == "strict":
                    res[f"{m}_strict_ci95"] = bootstrap_ci(xs, rng)
        diff = [float(i["finetuned_strict"]) - float(i["base_strict"]) for i in sub]
        res["diff_strict"] = sum(diff) / len(diff)
        res["diff_strict_ci95"] = bootstrap_ci(diff, rng)
        b = sum(i["base_strict"] and not i["finetuned_strict"] for i in sub)
        c = sum(i["finetuned_strict"] and not i["base_strict"] for i in sub)
        res["only_base_correct"], res["only_finetuned_correct"] = b, c
        res["mcnemar_p"] = mcnemar_exact(b, c)
        return res

    for t in tasks:
        sub = [i for i in items if i["task"] == t]
        metrics["by_task"][t] = block(sub)
        field_acc = {}
        for m in MODELS:
            fl = [i[f"{m}_fields"] for i in sub if i[f"{m}_fields"] is not None]
            if fl:
                field_acc[m] = {k: sum(f[k] for f in fl) / len(fl) for k in fl[0]}
        if field_acc:
            metrics["by_task"][t]["field_accuracy"] = field_acc
    metrics["overall"] = block(items)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    table = results_table(metrics, tasks)
    (RESULTS / "results_table.md").write_text(table, encoding="utf-8")
    print(table)

    with open(RESULTS / "per_item_scores.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["id", "task"] + [f"{m}_{k}" for m in MODELS for k in ("strict", "lenient", "valid_format")]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(items)

    write_review_files(items, test, preds)


def results_table(m: dict, tasks: list[str]) -> str:
    lines = [
        "| Task | n | Base strict % [95% CI] | Fine-tuned strict % [95% CI] | Diff (pp) [95% CI] | McNemar p | Base lenient % | FT lenient % | Base valid format % | FT valid format % |",
        "| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in [*[(t, m["by_task"][t]) for t in tasks], ("**overall**", m["overall"])]:
        bl, bh = r["base_strict_ci95"]
        fl, fh = r["finetuned_strict_ci95"]
        dl, dh = r["diff_strict_ci95"]
        p = r["mcnemar_p"]
        lines.append(
            f"| {name} | {r['n']} | {pct(r['base_strict'])} [{pct(bl)}, {pct(bh)}] | "
            f"{pct(r['finetuned_strict'])} [{pct(fl)}, {pct(fh)}] | "
            f"{100 * r['diff_strict']:+.1f} [{100 * dl:+.1f}, {100 * dh:+.1f}] | "
            f"{'<0.001' if p < 0.001 else f'{p:.3f}'} | {pct(r['base_lenient'])} | {pct(r['finetuned_lenient'])} | "
            f"{pct(r['base_valid_format'])} | {pct(r['finetuned_valid_format'])} |")
    for t in tasks:
        fa = m["by_task"][t].get("field_accuracy")
        if fa:
            keys = list(fa["base"])
            lines += ["", f"Field accuracy, {t} (lenient parse): " + ", ".join(
                f"{k} {pct(fa['base'][k])}% -> {pct(fa['finetuned'][k])}%" for k in keys)]
    return "\n".join(lines) + "\n"


def write_review_files(items, test, preds) -> None:
    rng = random.Random(SEED)
    per_task = {"intent": 8, "extraction": 8, "tool_call": 7, "math": 7}
    sample = []
    for t, k in per_task.items():
        pool = sorted(i["id"] for i in items if i["task"] == t)
        sample += rng.sample(pool, k)
    by_id = {i["id"]: i for i in items}
    with open(RESULTS / "hand_check_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "task", "message", "reference", "base_output", "finetuned_output",
                    "auto_base", "auto_finetuned", "hand_base", "hand_finetuned", "note"])
        for tid in sample:
            t, i = test[tid], by_id[tid]
            w.writerow([tid, t["task"], payload_text(t["instruction"]), t["reference"],
                        preds[tid]["base"], preds[tid]["finetuned"],
                        int(i["base_strict"]), int(i["finetuned_strict"]), "", "", ""])
    with open(RESULTS / "finetuned_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "task", "message", "reference", "finetuned_output", "valid_format", "lenient_correct",
                    "cause (data/model/training)", "explanation"])
        for i in items:
            if not i["finetuned_strict"]:
                t = test[i["id"]]
                w.writerow([i["id"], i["task"], payload_text(t["instruction"]), t["reference"],
                            preds[i["id"]]["finetuned"], int(i["finetuned_valid_format"]),
                            int(i["finetuned_lenient"]), "", ""])


if __name__ == "__main__":
    main()
