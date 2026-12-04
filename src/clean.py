"""Part A - clean raw_train.jsonl.

Run:  python src/clean.py
Out:  data/train.jsonl, data/val.jsonl         (chat-formatted, ready for SFT)
      data/clean_all.jsonl                     (all kept rows, before split)
      removed_rows.csv                         (id,action,reason)
      reports/cleaning_report.json / .md       (counts per step)
      reports/review_*.csv                     (rows listed for manual review)

Rules for deciding what to do with a row:
  * remove - the response is missing, a refusal, cut off, in the wrong
             language with no recoverable working, or has wrong reasoning,
             or the row leaks the test set or duplicates another row.
             Rebuilding such responses would mean training on text we wrote
             ourselves rather than collected data.
  * fix    - the response has the right structure but one field or label
             is wrong, and the rule-based checker for the task (oracles.py)
             gives the correct value without ambiguity. We change only
             that field.
  * mask   - personal data (emails, phone numbers, contact names) in the
             user message, replaced with typed placeholders.
The steps run in a fixed order, with no randomness except the final
train/validation split (seed 42).
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (INTENTS, ROOT, SEED, TOOL_SIGNATURES, core_text, normalize,
                    payload_text, read_jsonl, split_instruction, write_jsonl)
from oracles import (ANSWER_LINE, ORACLES, extraction_oracle, intent_oracle,
                     math_answer, math_oracle, math_working_errors, tool_oracle)

RAW = ROOT / "raw_train.jsonl"
TEST = ROOT / "test.jsonl"
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
VAL_FRACTION = 0.10

# The default Qwen2.5 system prompt. We pass no system message, so
# apply_chat_template inserts this one; the notebook checks that our
# rendering matches the tokenizer's exactly.
QWEN_DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

REFUSAL = re.compile(r"\b(sorry|cannot|can't help|unable to|as an ai)\b", re.I)

# Non-English intent labels found in the data, mapped to the English label.
# Every mapping is also checked against the rule-based intent checker.
FOREIGN_INTENTS = {
    "bestellstatus": "order_status",
    "bestellung_stornieren": "cancel_order", "cancelar_pedido": "cancel_order",
    "rueckerstattung": "refund_request",
    "adresse_aendern": "change_address", "cambiar_direccion": "change_address",
    "changer_adresse": "change_address",
    "technisches_problem": "technical_issue", "probleme_technique": "technical_issue",
    "problema_facturacion": "billing_issue", "probleme_facturation": "billing_issue",
    "hablar_con_agente": "speak_to_agent", "mit_mitarbeiter_sprechen": "speak_to_agent",
}
FOREIGN_KEYS = {
    "produkt": "product", "menge": "quantity", "stadt": "city", "lieferdatum": "delivery_date",      # de
    "producto": "product", "cantidad": "quantity", "ciudad": "city", "fecha_entrega": "delivery_date",  # es
    "produit": "product", "quantite": "quantity", "ville": "city", "date_livraison": "delivery_date",   # fr
}
FOREIGN_MATH = re.compile(r"^(Antwort|Respuesta|Réponse)\s*:", re.M)

# Personal data in user messages. All of it looks synthetic (example.org /
# example.com / example.net domains, 555 and Ofcom drama-range numbers), but
# we mask it anyway: the model should learn to ignore contact details, and a
# real data pipeline must not depend on the PII being fake.
PII_PATTERNS = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[EMAIL]"),
    ("phone", re.compile(r"\+\d[\d ()-]{6,}\d"), "[PHONE]"),
    ("name", re.compile(r"(?<=Contact: )[A-Z][a-z]+ [A-Z][a-z]+(?=,)", re.I), "[NAME]"),
    ("name", re.compile(r"(?<=This is )[A-Z][a-z]+ [A-Z][a-z]+(?=, you can reach)", re.I), "[NAME]"),
]


def dumps(obj) -> str:
    """Compact JSON, the exact serialisation used by every clean row."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def render_chat(instruction: str, response: str | None) -> str:
    """Qwen2.5 ChatML rendering (identical to tokenizer.apply_chat_template)."""
    text = (f"<|im_start|>system\n{QWEN_DEFAULT_SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n")
    if response is not None:
        text += f"{response}<|im_end|>\n"
    return text


class Ledger:
    """Records every action so removed_rows.csv and the report can't drift
    apart from what the code actually did."""

    def __init__(self):
        self.events: list[dict] = []          # one per (row, action)
        self.step_counts: list[dict] = []

    def log(self, step: str, rid: str, action: str, reason: str):
        self.events.append({"step": step, "id": rid, "action": action, "reason": reason})

    def close_step(self, step: str, description: str, before: int, after: int):
        n = Counter(e["action"] for e in self.events if e["step"] == step)
        self.step_counts.append({"step": step, "description": description,
                                 "rows_in": before, "rows_out": after,
                                 "removed": n["removed"], "fixed": n["fixed"], "masked": n["masked"]})


def main() -> None:
    rows = read_jsonl(RAW)
    test = read_jsonl(TEST)
    L = Ledger()
    review: dict[str, list[dict]] = defaultdict(list)

    def step(name, desc, fn):
        nonlocal rows
        before = len(rows)
        rows = fn(rows)
        L.close_step(name, desc, before, len(rows))

    # ------------------------------------------------ 0. schema sanity checks
    def s0(rs):
        ids = Counter(r["id"] for r in rs)
        assert all(v == 1 for v in ids.values()), "duplicate ids"
        assert all(r["task"] in ORACLES for r in rs), "unknown task"
        heads = defaultdict(set)
        for r in rs:
            heads[r["task"]].add(split_instruction(r["instruction"])[0])
        for r in test:
            heads[r["task"]].add(split_instruction(r["instruction"])[0])
        assert all(len(h) == 1 for h in heads.values()), "task prompts differ between rows"
        return rs
    step("0_schema", "Schema checks: unique ids, known tasks, one prompt per task shared with test.jsonl", s0)

    # --------------------------------------------- 1. test-set decontamination
    t_exact = {r["instruction"] for r in test}
    t_norm = {normalize(r["instruction"]) for r in test}
    t_core = {(r["task"], core_text(r["instruction"])): r["id"] for r in test}

    def s1(rs):
        keep = []
        for r in rs:
            key = (r["task"], core_text(r["instruction"]))
            if key in t_core:
                tid = t_core[key]
                if r["instruction"] in t_exact:
                    why = f"test leakage: identical to {tid}"
                elif normalize(r["instruction"]) in t_norm:
                    why = f"test leakage: same as {tid} up to case/punctuation/whitespace"
                else:
                    why = f"test leakage: same message as {tid} apart from greeting/sign-off/contact details"
                L.log("1_test_leakage", r["id"], "removed", why)
            else:
                keep.append(r)
        return keep
    step("1_test_leakage", "Remove rows whose user message matches a test.jsonl item (exact, normalised, or same core message)", s1)

    # ------------------------------------------------- 2. empty responses
    def s2(rs):
        keep = []
        for r in rs:
            if not r["response"].strip():
                L.log("2_empty", r["id"], "removed", "empty response")
            else:
                keep.append(r)
        return keep
    step("2_empty", "Remove rows with an empty response", s2)

    # ------------------------------------------------- 3. refusals
    def s3(rs):
        keep = []
        for r in rs:
            if REFUSAL.search(r["response"]):
                L.log("3_refusal", r["id"], "removed", f"refusal instead of an answer: {r['response'][:60]!r}")
            else:
                keep.append(r)
        return keep
    step("3_refusal", "Remove refusal / boilerplate responses (the task is always answerable)", s3)

    # ------------------------------------------------- 4. wrong language
    def s4(rs):
        keep = []
        for r in rs:
            t, resp = r["task"], r["response"]
            if t == "intent" and resp in FOREIGN_INTENTS:
                new = FOREIGN_INTENTS[resp]
                if intent_oracle(r["instruction"]) not in (None, new):
                    L.log("4_language", r["id"], "removed", f"non-English label {resp!r} that does not fit the message")
                    continue
                r["response"] = new
                L.log("4_language", r["id"], "fixed", f"non-English intent label {resp!r} -> {new!r}")
            elif t == "extraction" and resp.lstrip().startswith("{"):
                try:
                    obj = json.loads(resp)
                except json.JSONDecodeError:
                    keep.append(r)   # truncated JSON is handled in step 5
                    continue
                if isinstance(obj, dict) and any(k in FOREIGN_KEYS for k in obj):
                    r["response"] = dumps({FOREIGN_KEYS.get(k, k): v for k, v in obj.items()})
                    L.log("4_language", r["id"], "fixed",
                          f"non-English JSON keys {list(obj)} -> English keys")
            elif t == "math" and FOREIGN_MATH.search(resp):
                L.log("4_language", r["id"], "removed",
                      "non-English answer with no working and no 'Answer:' line")
                continue
            keep.append(r)
        return keep
    step("4_language", "Fix non-English intent labels / JSON keys (fixed mapping); remove non-English math answers", s4)

    # --------------------------------------- 5. truncated / malformed output
    def s5(rs):
        keep = []
        for r in rs:
            t, resp = r["task"], r["response"]
            why = None
            if t in ("extraction", "tool_call"):
                try:
                    obj = json.loads(resp)
                    if not isinstance(obj, dict):
                        why = "response is not a JSON object"
                except json.JSONDecodeError:
                    why = f"truncated / invalid JSON: {resp[-30:]!r}"
            elif t == "math":
                lines = resp.rstrip().splitlines()
                if not lines or not ANSWER_LINE.fullmatch(lines[-1].strip()):
                    why = f"truncated: no final 'Answer: <number>' line (ends {resp[-25:]!r})"
            elif t == "intent" and resp not in INTENTS:
                why = f"label {resp!r} is not one of the 8 intents"
            if why:
                L.log("5_truncated", r["id"], "removed", why)
            else:
                keep.append(r)
        return keep
    step("5_truncated", "Remove truncated or malformed responses (invalid JSON, missing Answer line, unknown label)", s5)

    # ------------------------------------ 6. content errors (oracle checks)
    def s6(rs):
        keep = []
        for r in rs:
            t, resp, ins = r["task"], r["response"], r["instruction"]
            if t == "intent":
                exp = intent_oracle(ins)
                if exp is None:
                    review["intent_unparsed"].append(r)
                elif exp != resp:
                    r["response"] = exp
                    L.log("6_content", r["id"], "fixed", f"wrong intent label {resp!r} -> {exp!r} (message wording)")
            elif t == "extraction":
                exp, got = extraction_oracle(ins), json.loads(resp)
                if exp is None:
                    review["extraction_unparsed"].append(r)
                elif got != exp:
                    if set(got) != set(exp):
                        L.log("6_content", r["id"], "removed", f"wrong JSON keys {sorted(got)}")
                        continue
                    diffs = [f"{k} {got[k]!r}->{exp[k]!r}" for k in exp if got[k] != exp[k]]
                    r["response"] = dumps(exp)
                    L.log("6_content", r["id"], "fixed", "value does not match message: " + "; ".join(diffs))
            elif t == "tool_call":
                exp, got = tool_oracle(ins), json.loads(resp)
                if exp is None:
                    review["tool_unparsed"].append(r)
                elif got != exp:
                    issues = []
                    if got.get("tool") != exp["tool"]:
                        issues.append(f"tool {got.get('tool')!r}->{exp['tool']!r}")
                    ga, ea = got.get("arguments", {}), exp["arguments"]
                    if set(ga) != set(ea) and got.get("tool") == exp["tool"]:
                        issues.append(f"argument names {sorted(ga)} invalid for {exp['tool']}")
                    if exp["tool"] == "convert_currency" and ga.get("from") == ea["to"] and ga.get("to") == ea["from"]:
                        issues.append("from/to currencies swapped")
                    issues += [f"{k} {ga.get(k)!r}->{ea[k]!r}" for k in ea
                               if k in ga and ga[k] != ea[k] and k not in ("from", "to")]
                    r["response"] = dumps(exp)
                    L.log("6_content", r["id"], "fixed", "; ".join(issues) or "arguments do not match request")
            elif t == "math":
                exp, got = math_oracle(ins), math_answer(resp)
                errs = math_working_errors(resp)
                if exp is None:
                    review["math_unparsed"].append(r)
                elif abs(float(got) - float(exp)) > 0.011 or errs:
                    detail = f"wrong arithmetic in working: {errs[0]!r}" if errs else "working is right but final answer is wrong"
                    L.log("6_content", r["id"], "removed",
                          f"{detail}; answer {got} but correct is {exp} (reasoning would need rewriting)")
                    continue
            keep.append(r)
        return keep
    step("6_content", "Check every answer with the rule-based checker for its task: fix wrong labels/fields, remove wrong math", s6)

    # ------------------------------------------------------- 7. PII masking
    def s7(rs):
        for r in rs:
            head, payload = split_instruction(r["instruction"])
            found = []
            for kind, pat, repl in PII_PATTERNS:
                payload, n = pat.subn(repl, payload)
                if n:
                    found.append(kind)
            if found:
                r["instruction"] = f"{head}\n\n{payload}"
                kinds = sorted(set(found), key=found.index)
                L.log("7_pii", r["id"], "masked", "personal data in message: " + ", ".join(kinds))
            assert not PII_PATTERNS[0][1].search(r["response"]), f"PII in response {r['id']}"
        return rs
    step("7_pii", "Mask emails, phone numbers and contact names in the user message", s7)

    # ------------------------------------------- 8. duplicates (after fixes)
    def s8(rs):
        seen_exact: dict[tuple, tuple[str, str]] = {}
        seen_core: dict[tuple, tuple[str, str]] = {}
        keep = []
        for r in rs:  # rows are in id order, so the earliest copy is kept
            ek = (r["task"], normalize(r["instruction"]), r["response"])
            ck = (r["task"], core_text(r["instruction"]))
            if ek in seen_exact:
                first, first_ins = seen_exact[ek]
                kind = ("exact duplicate" if first_ins == r["instruction"]
                        else "duplicate up to case/whitespace/punctuation")
                L.log("8_duplicates", r["id"], "removed", f"{kind} of {first}")
                continue
            if ck in seen_core:
                first, first_resp = seen_core[ck]
                if first_resp != r["response"]:
                    review["conflicting_duplicates"].append(r)
                    L.log("8_duplicates", r["id"], "removed",
                          f"same message as {first} but different answer (kept the checked one)")
                else:
                    L.log("8_duplicates", r["id"], "removed",
                          f"near-duplicate of {first} (differs only in greeting/sign-off/contact details)")
                continue
            seen_exact[ek] = (r["id"], r["instruction"])
            seen_core[ck] = (r["id"], r["response"])
            keep.append(r)
        return keep
    step("8_duplicates", "Remove exact and near duplicates, keeping the first copy (run after fixes so corrected copies match)", s8)

    # ------------------------------------------------ 9. final verification
    for r in rows:
        assert (r["task"], core_text(r["instruction"])) not in t_core, f"leak survived: {r['id']}"
        exp = ORACLES[r["task"]](r["instruction"])
        if r["task"] == "math":
            assert abs(float(math_answer(r["response"])) - float(exp)) <= 0.011
        elif r["task"] == "intent":
            assert r["response"] == exp
        else:
            assert json.loads(r["response"]) == exp and r["response"] == dumps(exp)
            if r["task"] == "tool_call":
                obj = json.loads(r["response"])
                assert tuple(obj["arguments"]) == TOOL_SIGNATURES[obj["tool"]]

    # --------------------------------------------- 10. split + chat format
    rng = random.Random(SEED)
    train, val = [], []
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        rng.shuffle(group)
        n_val = round(len(group) * VAL_FRACTION)
        val += group[:n_val]
        train += group[n_val:]
    rng.shuffle(train)
    rng.shuffle(val)

    def to_chat(r):
        return {"id": r["id"], "task": r["task"],
                "messages": [{"role": "user", "content": r["instruction"]},
                             {"role": "assistant", "content": r["response"]}],
                "text": render_chat(r["instruction"], r["response"])}

    write_jsonl(DATA / "clean_all.jsonl", sorted(rows, key=lambda r: r["id"]))
    write_jsonl(DATA / "train.jsonl", [to_chat(r) for r in train])
    write_jsonl(DATA / "val.jsonl", [to_chat(r) for r in val])

    # ----------------------------------------------------- removed_rows.csv
    # One line per (row, action). A row that was fixed or masked and later
    # removed (e.g. as a duplicate) is listed once, as removed.
    removed_ids = {e["id"] for e in L.events if e["action"] == "removed"}
    out = []
    for e in L.events:
        if e["id"] in removed_ids and e["action"] != "removed":
            continue
        out.append(e)
    out.sort(key=lambda e: (e["id"], ["removed", "fixed", "masked"].index(e["action"])))
    with open(ROOT / "removed_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "action", "reason"])
        for e in out:
            w.writerow([e["id"], e["action"], e["reason"]])

    # ---------------------------------------------------------- reports
    REPORTS.mkdir(exist_ok=True)
    for name, rs in review.items():
        with open(REPORTS / f"review_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "task", "message", "response"])
            for r in rs:
                w.writerow([r["id"], r["task"], payload_text(r["instruction"]), r["response"]])

    raw = read_jsonl(RAW)
    summary = {
        "raw_rows": len(raw),
        "kept_rows": len(rows),
        "train_rows": len(train),
        "val_rows": len(val),
        "unique_rows_touched": len({e["id"] for e in out}),
        "final_actions": dict(Counter(e["action"] for e in out)),
        "steps": L.step_counts,
        "kept_by_task": dict(Counter(r["task"] for r in rows)),
        "train_by_task": dict(Counter(r["task"] for r in train)),
        "val_by_task": dict(Counter(r["task"] for r in val)),
        "intent_label_distribution_kept": dict(Counter(r["response"] for r in rows if r["task"] == "intent")),
        "rows_for_manual_review": {k: len(v) for k, v in review.items()},
        "detail_by_reason": detail_counts(L.events),
        "sha256": {p: sha256(ROOT / p) for p in
                   ("raw_train.jsonl", "test.jsonl", "data/train.jsonl", "data/val.jsonl", "removed_rows.csv")},
    }
    (REPORTS / "cleaning_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (REPORTS / "cleaning_report.md").write_text(markdown_report(summary), encoding="utf-8")
    print(markdown_report(summary))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def detail_counts(events) -> dict:
    """Group reasons into problem categories for the README table."""
    cats = Counter()
    for e in events:
        r = e["reason"]
        if e["step"] == "6_content":
            if r.startswith("wrong intent"):
                key = "intent: wrong label"
            elif r.startswith("value does not match"):
                fields = sorted({p.split()[0] for p in r.split(": ", 1)[1].split("; ")})
                key = "extraction: wrong " + "+".join(fields)
            elif "wrong arithmetic" in r or "final answer is wrong" in r:
                key = "math: wrong arithmetic/answer"
            else:
                if "swapped" in r:
                    key = "tool_call: from/to currencies swapped"
                elif r.startswith("tool "):
                    key = "tool_call: wrong tool name"
                elif "time" in r:
                    key = "tool_call: wrong 24h time"
                else:
                    key = "tool_call: other argument error"
        elif e["step"] == "8_duplicates":
            key = ("duplicate: exact" if r.startswith("exact duplicate") else
                   "duplicate: case/whitespace/punctuation only" if r.startswith("duplicate up to") else
                   "duplicate: conflicting" if "different answer" in r else
                   "duplicate: near (greeting/sign-off/contact details)")
        elif e["step"] == "1_test_leakage":
            key = ("leakage: identical" if "identical" in r else
                   "leakage: normalised match" if "case/punctuation" in r else "leakage: same core message")
        elif e["step"] == "7_pii":
            key = "pii: " + r.split(": ", 1)[1]
        else:
            key = e["step"].split("_", 1)[1]
        cats[f"{key} [{e['action']}]"] += 1
    return dict(sorted(cats.items()))


def markdown_report(s: dict) -> str:
    lines = ["# Cleaning report", "",
             f"Raw rows: **{s['raw_rows']}**, kept: **{s['kept_rows']}** "
             f"(train {s['train_rows']}, validation {s['val_rows']}). "
             f"Rows touched: {s['unique_rows_touched']} "
             f"({', '.join(f'{v} {k}' for k, v in s['final_actions'].items())}).", "",
             "| Step | What it does | Rows in | Removed | Fixed | Masked | Rows out |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for st in s["steps"]:
        lines.append(f"| {st['step']} | {st['description']} | {st['rows_in']} | {st['removed']} | "
                     f"{st['fixed']} | {st['masked']} | {st['rows_out']} |")
    lines += ["", "## Problems by type", "", "| Problem [action] | Rows |", "| --- | ---: |"]
    lines += [f"| {k} | {v} |" for k, v in s["detail_by_reason"].items()]
    lines += ["", "## Kept rows per task", "", "| Task | Kept | Train | Val |", "| --- | ---: | ---: | ---: |"]
    for t in sorted(s["kept_by_task"]):
        lines.append(f"| {t} | {s['kept_by_task'][t]} | {s['train_by_task'].get(t, 0)} | {s['val_by_task'].get(t, 0)} |")
    lines += ["", f"Intent labels after cleaning: {s['intent_label_distribution_kept']}",
              "", f"Rows the checkers could not parse (kept, listed for manual review): {s['rows_for_manual_review'] or 'none'}",
              "", "## Checksums (sha256)", ""]
    lines += [f"- `{k}`: `{v}`" for k, v in s["sha256"].items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
