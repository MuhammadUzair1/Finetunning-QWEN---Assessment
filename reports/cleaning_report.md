# Cleaning report

Raw rows: **2000**, kept: **1577** (train 1418, validation 159). Rows touched: 562 (423 removed, 88 fixed, 51 masked).

| Step | What it does | Rows in | Removed | Fixed | Masked | Rows out |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0_schema | Schema checks: unique ids, known tasks, one prompt per task shared with test.jsonl | 2000 | 0 | 0 | 0 | 2000 |
| 1_test_leakage | Remove rows whose user message matches a test.jsonl item (exact, normalised, or same core message) | 2000 | 49 | 0 | 0 | 1951 |
| 2_empty | Remove rows with an empty response | 1951 | 15 | 0 | 0 | 1936 |
| 3_refusal | Remove refusal / boilerplate responses (the task is always answerable) | 1936 | 15 | 0 | 0 | 1921 |
| 4_language | Fix non-English intent labels / JSON keys (fixed mapping); remove non-English math answers | 1921 | 16 | 33 | 0 | 1905 |
| 5_truncated | Remove truncated or malformed responses (invalid JSON, missing Answer line, unknown label) | 1905 | 60 | 0 | 0 | 1845 |
| 6_content | Check every answer with the rule-based checker for its task: fix wrong labels/fields, remove wrong math | 1845 | 20 | 60 | 0 | 1825 |
| 7_pii | Mask emails, phone numbers and contact names in the user message | 1825 | 0 | 0 | 56 | 1825 |
| 8_duplicates | Remove exact and near duplicates, keeping the first copy (run after fixes so corrected copies match) | 1825 | 248 | 0 | 0 | 1577 |

## Problems by type

| Problem [action] | Rows |
| --- | ---: |
| duplicate: case/whitespace/punctuation only [removed] | 62 |
| duplicate: exact [removed] | 106 |
| duplicate: near (greeting/sign-off/contact details) [removed] | 80 |
| empty [removed] | 15 |
| extraction: wrong delivery_date [fixed] | 11 |
| extraction: wrong quantity [fixed] | 9 |
| intent: wrong label [fixed] | 20 |
| language [fixed] | 33 |
| language [removed] | 16 |
| leakage: identical [removed] | 12 |
| leakage: normalised match [removed] | 6 |
| leakage: same core message [removed] | 31 |
| math: wrong arithmetic/answer [removed] | 20 |
| pii: email, name [masked] | 10 |
| pii: email, phone [masked] | 11 |
| pii: email, phone, name [masked] | 20 |
| pii: phone [masked] | 15 |
| refusal [removed] | 15 |
| tool_call: from/to currencies swapped [fixed] | 7 |
| tool_call: wrong 24h time [fixed] | 5 |
| tool_call: wrong tool name [fixed] | 8 |
| truncated [removed] | 60 |

## Kept rows per task

| Task | Kept | Train | Val |
| --- | ---: | ---: | ---: |
| extraction | 446 | 401 | 45 |
| intent | 357 | 321 | 36 |
| math | 377 | 339 | 38 |
| tool_call | 397 | 357 | 40 |

Intent labels after cleaning: {'technical_issue': 41, 'refund_request': 56, 'order_status': 54, 'cancel_order': 43, 'change_address': 53, 'billing_issue': 39, 'product_question': 32, 'speak_to_agent': 39}

Rows the checkers could not parse (kept, listed for manual review): none

## Checksums (sha256)

- `raw_train.jsonl`: `b29c2eb9d420b15158dbca51127ea785410f5164d1b4adafd433488046f3396e`
- `test.jsonl`: `29c13259f337d7db0a28ebc59c5719ff3b22aeedc090b4224a92853c1c1ffc79`
- `data/train.jsonl`: `58f1a7c3a5bcbe18e03f88fda2910a875fb16095f3e573512e87b03772e0608d`
- `data/val.jsonl`: `587b4bde80c91332e37a0a472503c1c5a4efce64e0ebc3ca18e9c60bb6eff276`
- `removed_rows.csv`: `9a60a11d5c3adb0b0cdc3d8c37db4177444f0c537ca10bf502017f16dd7ec058`
