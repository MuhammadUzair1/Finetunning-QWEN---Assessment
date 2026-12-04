"""Audit test.jsonl references with the rule-based checkers.

This is read-only and evaluation-side: it does not change test.jsonl and
feeds nothing back into training. The checkers were frozen (designed on
raw_train.jsonl only) before this script was run. A disagreement means
either the reference or the checker is wrong; each one is listed for manual
review so we know whether the measured accuracy has a ceiling below 100%.

Run:  python src/audit_test.py   ->  results/test_reference_audit.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, payload_text, read_jsonl
from oracles import ORACLES, math_answer


def main() -> None:
    test = read_jsonl(ROOT / "test.jsonl")
    rows = []
    for r in test:
        exp = ORACLES[r["task"]](r["instruction"])
        ref = r["reference"]
        if exp is None:
            status = "checker could not parse"
        elif r["task"] == "math":
            got = math_answer(ref)
            status = "agree" if got and abs(float(got) - float(exp)) <= 0.011 else "disagree"
        elif r["task"] == "intent":
            status = "agree" if ref == exp else "disagree"
        else:
            status = "agree" if json.loads(ref) == exp else "disagree"
        if status != "agree":
            rows.append([r["id"], r["task"], payload_text(r["instruction"]), ref,
                         json.dumps(exp) if isinstance(exp, dict) else exp, status])
    out = ROOT / "results" / "test_reference_audit.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "task", "message", "reference", "checker_answer", "status"])
        w.writerows(rows)
    print(f"{len(test) - len(rows)}/{len(test)} references agree with the checkers; "
          f"{len(rows)} listed in {out.relative_to(ROOT)}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
