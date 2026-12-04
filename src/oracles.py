"""Rule-based reference solvers ("oracles"), one per task.

The training data is generated from a small number of templates (see
reports/cleaning_report.md). Because of that, the correct answer can be
recomputed from the user message alone. Each oracle returns the expected
answer, or None when it cannot parse the message confidently. Returning None
never triggers an automatic change: such rows are kept as-is and listed for
manual review.

The oracles were written and checked against raw_train.jsonl only. test.jsonl
was not used to design or tune them.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from common import (CITIES, CURRENCY_CODES, CURRENCY_NAMES, MONTHS,
                    NUMBER_WORDS, PRODUCTS, fmt_number, payload_text)

MONTH_RE = "|".join(MONTHS)


# ----------------------------------------------------------------- primitives
def parse_dates(text: str) -> list[str]:
    """All dates in the text, as YYYY-MM-DD, in order of appearance.
    Slash dates are DD/MM/YYYY: in the training data 112/112 slash dates have
    a second field <= 12 and many have a first field > 12."""
    found: list[tuple[int, str]] = []
    pats = [
        (r"\b(\d{4})-(\d{2})-(\d{2})\b", lambda m: (int(m[1]), int(m[2]), int(m[3]))),
        (r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", lambda m: (int(m[3]), int(m[2]), int(m[1]))),
        (rf"\b(\d{{1,2}}) ({MONTH_RE}) (\d{{4}})\b", lambda m: (int(m[3]), MONTHS[m[2].lower()], int(m[1]))),
        (rf"\b({MONTH_RE}) (\d{{1,2}}),? (\d{{4}})\b", lambda m: (int(m[3]), MONTHS[m[1].lower()], int(m[2]))),
    ]
    for pat, conv in pats:
        for m in re.finditer(pat, text, flags=re.I):
            try:
                y, mo, d = conv(m)
                found.append((m.start(), date(y, mo, d).isoformat()))
            except ValueError:
                continue
    return [d for _, d in sorted(found)]


def to_24h(h: int, mnt: int, ampm: str | None) -> str:
    if ampm:
        ampm = ampm.lower()
        if ampm == "pm" and h != 12:
            h += 12
        if ampm == "am" and h == 12:
            h = 0
    return f"{h:02d}:{mnt:02d}"


def _num(tok: str) -> int | None:
    tok = tok.lower()
    if tok.isdigit():
        return int(tok)
    return NUMBER_WORDS.get(tok)


def find_city(text: str) -> str | None:
    hits = [c for c in CITIES if re.search(rf"\b{re.escape(c)}\b", text, re.I)]
    return hits[0] if len(hits) == 1 else None


def find_product(text: str) -> tuple[str, re.Match] | None:
    hits = []
    for canon, plural in PRODUCTS.items():
        for form in (plural, canon):
            m = re.search(rf"\b{re.escape(form)}\b", text, re.I)
            if m:
                hits.append((canon, m))
                break
    return hits[0] if len(hits) == 1 else None


def round2(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------- intent
# Each rule is a phrase that appears in exactly one intent's templates.
INTENT_RULES: list[tuple[str, str]] = [
    (r"arrived broken|money back|i'd like a refund|haven't been refunded|"
     r"how do i get a refund|please refund order", "refund_request"),
    (r"want to cancel|please cancel order|please stop order|cancel my .+ order|"
     r"by mistake\. can you cancel", "cancel_order"),
    (r"change the shipping address|update the delivery address|instead of my home address|"
     r"to my office in .+ instead|wrong street", "change_address"),
    (r"where is my order|tracking for|status of order|be delivered to|"
     r"no tracking update|shipped yet", "order_status"),
    (r"customer service representative|real person|connect me to support staff|"
     r"human agent|phone number where i can talk", "speak_to_agent"),
    (r"can't log in|keeps disconnecting|won't install|app crashes|won't connect to my laptop",
     "technical_issue"),
    (r"card was charged|charge i don't recognise|charged twice|extra fee on my invoice|"
     r"discount code wasn't applied", "billing_issue"),
    (r"in stock|work with a mac|difference between|available in black|warranty|how heavy",
     "product_question"),
]


def intent_oracle(instruction: str) -> str | None:
    text = re.sub(r"\s+", " ", payload_text(instruction).lower())
    labels = {lab for pat, lab in INTENT_RULES if re.search(pat, text)}
    return labels.pop() if len(labels) == 1 else None


# ----------------------------------------------------------------- extraction
def extraction_oracle(instruction: str) -> dict | None:
    text = re.sub(r"\s+", " ", payload_text(instruction))
    # ignore contact details (phone digits would confuse number parsing)
    text = re.split(r"(?i)\s*(?:contact:|please email me at|my number is|this is \S+ \S+, you can reach)", text)[0]
    prod = find_product(text)
    city = find_city(text)
    dates = parse_dates(text)
    if not prod or not city or len(dates) != 1:
        return None
    canon, pm = prod
    qty = None
    m = re.search(r"quantity (\d+)", text, re.I)
    if m:
        qty = int(m[1])
    else:
        before = text[: pm.start()].rstrip()
        m = re.search(r"(\w+)(?: x| new)?$", before, re.I)
        if m:
            qty = _num(m[1])
    if qty is None:
        return None
    return {"product": canon, "quantity": qty, "city": city, "delivery_date": dates[0]}


# ------------------------------------------------------------------ tool_call
def tool_oracle(instruction: str) -> dict | None:
    text = re.sub(r"\s+", " ", payload_text(instruction)).strip()
    low = text.lower()

    if re.search(r"\border\b", low) and (m := re.search(r"#?\b([a-z]\d{5})\b", text, re.I)):
        return {"tool": "get_order_status", "arguments": {"order_id": m[1].upper()}}

    if re.search(r"weather|rain|umbrella|forecast", low):
        city, dates = find_city(text), parse_dates(text)
        if city and len(dates) == 1:
            return {"tool": "get_weather", "arguments": {"city": city, "date": dates[0]}}
        return None

    m = re.search(r"(?:book a meeting with|schedule a call with|set up time with) (.+?) (?:on|for) ", text, re.I)
    if m:
        dates = parse_dates(text)
        t = re.findall(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", text, re.I)
        if len(dates) == 1 and len(t) == 1:
            h, mi, ap = t[0]
            return {"tool": "book_meeting", "arguments": {
                "person": m[1], "date": dates[0], "time": to_24h(int(h), int(mi), ap or None)}}
        return None

    cur = "|".join(sorted(list(CURRENCY_NAMES) + [c.lower() for c in CURRENCY_CODES], key=len, reverse=True))
    pats = [
        rf"convert (\d[\d,]*(?:\.\d+)?) ({cur}) to ({cur})",
        rf"how much is (\d[\d,]*(?:\.\d+)?) ({cur}) in ({cur})",
        rf"what's (\d[\d,]*(?:\.\d+)?) ({cur}) in ({cur})",
        rf"i have (\d[\d,]*(?:\.\d+)?) ({cur})\. how many ({cur}) is that",
    ]
    for p in pats:
        if m := re.search(p, low):
            amt = float(m[1].replace(",", ""))
            code = lambda s: CURRENCY_NAMES.get(s, s.upper())
            return {"tool": "convert_currency", "arguments": {
                "amount": int(amt) if amt.is_integer() else amt,
                "from": code(m[2]), "to": code(m[3])}}
    return None


# ----------------------------------------------------------------------- math
def math_oracle(instruction: str) -> str | None:
    """Return the expected final answer as the dataset formats it."""
    t = re.sub(r"\s+", " ", payload_text(instruction).lower())
    D = Decimal
    if m := re.search(r"dinner costs (\d+(?:\.\d+)?)\. they add a (\d+)% tip and split the bill equally between (\d+) people", t):
        with_tip = round2(D(m[1]) * (1 + D(m[2]) / 100))
        return fmt_number(float(round2(with_tip / D(m[3]))))
    if m := re.search(r"handled (\d+), (\d+) and (\d+) chats", t):
        return fmt_number(float(round2(D(sum(int(x) for x in m.groups())) / 3)))
    if m := re.search(r"answers (\d+) requests per minute\. how many requests does it answer in (\d+) hours", t):
        return fmt_number(int(m[1]) * 60 * int(m[2]))
    if m := re.search(r"went from (\d+(?:\.\d+)?) to (\d+(?:\.\d+)?)\. by what percentage did it (increase|decrease)", t):
        a, b = D(m[1]), D(m[2])
        return fmt_number(float(round2(abs(b - a) / a * 100)))
    if m := re.search(r"buys (\d+) .+? at (\d+(?:\.\d+)?) each and uses a (\d+)% discount", t):
        sub = D(m[1]) * D(m[2])
        return fmt_number(float(sub - round2(sub * D(m[3]) / 100)))
    if m := re.search(r"order has (\d+) .+? priced at (\d+(?:\.\d+)?) each, plus a delivery fee of (\d+(?:\.\d+)?)", t):
        return fmt_number(float(D(m[1]) * D(m[2]) + D(m[3])))
    return None


ANSWER_LINE = re.compile(r"^Answer: (-?\d+(?:\.\d+)?)\s*$", re.M)


def math_answer(response: str) -> str | None:
    m = ANSWER_LINE.search(response)
    return m[1] if m else None


def math_working_errors(response: str) -> list[str]:
    """Lines of the form 'a op b [op c] = r' whose arithmetic is wrong."""
    bad = []
    for line in response.splitlines():
        m = re.search(r"(\d+(?:\.\d+)?(?:\s*[x+\-/]\s*\d+(?:\.\d+)?)+)\s*=\s*(\d+(?:\.\d+)?)", line)
        if not m:
            continue
        expr = m[1].replace("x", "*")
        try:
            val = eval(expr, {"__builtins__": {}})  # digits and + - * / only (regex-checked)
        except Exception:
            continue
        if abs(val - float(m[2])) > 0.011:
            bad.append(line.strip())
    return bad


ORACLES = {
    "intent": intent_oracle,
    "extraction": extraction_oracle,
    "tool_call": tool_oracle,
    "math": math_oracle,
}
