"""Shared constants and helpers.

Everything here is derived from inspecting raw_train.jsonl (never test.jsonl).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

TASKS = ("intent", "extraction", "tool_call", "math")

INTENTS = (
    "order_status", "cancel_order", "refund_request", "change_address",
    "product_question", "technical_issue", "billing_issue", "speak_to_agent",
)

# Canonical product spelling used by the clean labels -> plural form seen in messages.
PRODUCTS = {
    "desk lamp": "desk lamps",
    "webcam": "webcams",
    "headset": "headsets",
    "laptop stand": "laptop stands",
    "docking station": "docking stations",
    "mechanical keyboard": "mechanical keyboards",
    "office chair": "office chairs",
    "USB-C cable": "USB-C cables",
    "external SSD": "external SSDs",
    "wireless mouse": "wireless mice",
    "standing desk": "standing desks",
    "monitor arm": "monitor arms",
}

CITIES = (
    "Abu Dhabi", "Cebu", "Chittagong", "Dhaka", "Doha", "Dubai", "Islamabad",
    "Jeddah", "Karachi", "Lahore", "London", "Manila", "Riyadh", "Singapore",
    "Sylhet", "Toronto",
)

CURRENCY_NAMES = {
    "us dollars": "USD", "euros": "EUR", "british pounds": "GBP",
    "canadian dollars": "CAD", "uae dirhams": "AED", "saudi riyals": "SAR",
    "pakistani rupees": "PKR", "bangladeshi taka": "BDT", "philippine pesos": "PHP",
}
CURRENCY_CODES = set(CURRENCY_NAMES.values())

TOOL_SIGNATURES = {
    "get_order_status": ("order_id",),
    "convert_currency": ("amount", "from", "to"),
    "get_weather": ("city", "date"),
    "book_meeting": ("person", "date", "time"),
}

NUMBER_WORDS = {
    w: i for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve "
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}

MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october "
    "november december".split(), start=1)}


# --------------------------------------------------------------------------- io
def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path | str, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------- text ops
def split_instruction(instruction: str) -> tuple[str, str]:
    """Return (task header, user payload). The payload is the 'Message:' /
    'Request:' / 'Problem:' block after the first blank line."""
    head, _, payload = instruction.partition("\n\n")
    return head, payload


def payload_text(instruction: str) -> str:
    """The user's text without its 'Message: ' style prefix."""
    _, payload = split_instruction(instruction)
    return payload.split(": ", 1)[1] if ": " in payload else payload


def normalize(text: str) -> str:
    """Case/whitespace/punctuation-insensitive form used for duplicate checks."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_GREETING = re.compile(r"^(hi there|hi|hello|hey)\s*,?\s*", re.I)
_SIGNOFF = re.compile(r"\s*(thanks|thank you|please help|cheers|:\))\s*[.!]?\s*$", re.I)


def core_text(instruction: str) -> str:
    """Normalised user text with greetings, sign-offs and contact details
    stripped. Two rows with the same core text are the same example dressed
    differently, so we treat them as duplicates (and as leakage vs test)."""
    text = payload_text(instruction)
    text = re.sub(r"\s+", " ", text).strip()
    # drop trailing contact blocks (raw or already masked)
    text = re.split(r"\s*(?:contact:|please email me at|my number is|this is \S+ \S+, you can reach)",
                    text, flags=re.I)[0]
    prev = None
    while prev != text:
        prev = text
        text = _GREETING.sub("", text)
        text = _SIGNOFF.sub("", text)
    return normalize(text)


def char_ngrams(text: str, n: int = 3) -> set[str]:
    t = normalize(text)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def fmt_number(x: float) -> str:
    """Format a number the way the dataset does: integers plainly, otherwise 2dp."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}"
