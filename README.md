# Customer-support assistant: data cleaning, LoRA fine-tuning and evaluation

Practical task for *Data Scientist (AI Training & Dataset Engineering)*. Base model **Qwen2.5-1.5B-Instruct**, fine-tuned with **LoRA** on a free Colab T4. Four tasks: `intent`, `extraction`, `tool_call`, `math`.

> **Results at a glance** (200 test items, strict exact match): base **49.0%** → fine-tuned **98.5%** (+49.5 points, 95% CI [+42.5, +56.5], McNemar p < 0.001). Extraction, intent and tool_call reach 100%; math 94%. Most of the gain is following the output format and conventions; arithmetic did not improve, and all 3 remaining errors are arithmetic slips. Full table and analysis in [§ C](#c-evaluation).
> Cleaning: 2,000 raw rows → **1,577 kept** (1,418 train / 159 validation). **562 rows were removed, fixed or masked** (423 removed, 88 fixed, 51 masked). Every one is listed in [`removed_rows.csv`](removed_rows.csv).

## Repository map

| Path | What it is |
| --- | --- |
| [`src/common.py`](src/common.py) | Constants (intents, products, cities, currencies) and text helpers |
| [`src/oracles.py`](src/oracles.py) | **Rule-based checkers**, one per task, that recompute the correct answer from the user message |
| [`src/clean.py`](src/clean.py) | Part A: the cleaning pipeline (deterministic, standard library only) |
| [`src/train.py`](src/train.py) | Part B: LoRA fine-tuning (transformers + peft), loss on assistant tokens only |
| [`src/predict.py`](src/predict.py) | Part C: base and fine-tuned outputs for the 200 test items, same prompt, greedy decoding |
| [`src/evaluate.py`](src/evaluate.py) | Part C: scoring, bootstrap CIs, McNemar test, hand-check and error sheets |
| [`src/audit_test.py`](src/audit_test.py) | Read-only check of the `test.jsonl` references with the frozen checkers |
| [`notebooks/finetune_and_evaluate.ipynb`](notebooks/finetune_and_evaluate.ipynb) | The Colab notebook that ran everything end to end (seed 42) |
| [`removed_rows.csv`](removed_rows.csv) | Every row removed, fixed or masked: `id,action,reason` |
| [`reports/cleaning_report.md`](reports/cleaning_report.md) | Row counts for every cleaning step, plus checksums of the data used for training |
| [`predictions.jsonl`](predictions.jsonl) | Raw, unedited outputs of both models: `{"id","base","finetuned"}` |
| [`results/`](results/) | Metrics, results table, loss curve, hand-check sheet, error analysis |
| [`scale_up_plan.pdf`](scale_up_plan.pdf) | Part D (2 pages). Source: [`scale_up_plan.md`](scale_up_plan.md), built with [`tools/build_pdf.py`](tools/build_pdf.py) |
| [`tests/test_oracles.py`](tests/test_oracles.py) | Unit tests for the edge cases of the checkers and the scorer (`python -m unittest discover -s tests`) |

**Reproduce.** Put `raw_train.jsonl` and `test.jsonl` in the repository root. They are not committed, because the task data must not be shared.
```bash
python src/clean.py          # Part A  (CPU, ~2 s, standard library only)
python src/audit_test.py     # optional test-reference audit
python -m unittest discover -s tests   # 10 unit tests
# Parts B and C on a GPU: run notebooks/finetune_and_evaluate.ipynb on Colab, or:
pip install -r requirements-train.txt
python src/train.py && python src/predict.py && python src/evaluate.py
```
`clean.py` is deterministic. The sha256 checksums of `data/train.jsonl` and `data/val.jsonl` in `reports/cleaning_report.md` match the Colab run, which shows the model was trained on exactly the data documented here.

---

## A. Data cleaning

### Approach: check every answer, not just its format
Profiling showed the data is built from a small number of templates:

| Task | Templates |
| --- | --- |
| intent | ~42 phrasings |
| extraction | 6 message shapes × 4 date formats |
| tool_call | 4 tools × a few phrasings |
| math | 6 problem types |

So the correct answer can be **recomputed from the user message alone**. [`src/oracles.py`](src/oracles.py) does this for each task: it parses dates in 4 formats, number words, 12h→24h times and currency names→ISO codes, and solves the 6 math problem types with half-up rounding. Every row is compared with the checker. This finds errors a format check cannot see: wrong labels, a quantity off by one, a day and month swapped, currencies swapped, wrong arithmetic.

**Validating the checkers.** They were written using `raw_train.jsonl` only.
1. They parse all 2,000 training rows, so nothing is left as "unparseable".
2. I read **all 220 disagreements** between checker and label by hand. In every one, the checker was right and the label was wrong.
3. Once the checkers were frozen, a read-only audit ([`src/audit_test.py`](src/audit_test.py)) found that they agree with **200/200** `test.jsonl` references. That is an out-of-sample check that the checkers reproduce the intended labels. It also shows the test references are clean, so 100% is reachable.

### What to do with each problem
- **remove** when the response is missing, a refusal, cut off, in the wrong language with no recoverable working, or has wrong reasoning; or when the row leaks the test set or duplicates another row. Rebuilding those responses would mean training on text I generated rather than collected data.
- **fix** when the response has the right structure but one label or field is wrong, *and* the checker gives the correct value without ambiguity. Only that field is changed, and the canonical compact JSON is kept.
- **mask** when the user message contains personal data (email, phone, contact name). It is replaced with `[EMAIL]`, `[PHONE]` or `[NAME]`.

### Problems found, in pipeline order

Counts are rows affected *at that step*. `removed_rows.csv` has one line per row with its *final* action, so a row fixed in step 6 and then removed as a duplicate in step 8 appears once, as `removed`.

| # | Step / problem | How I found it | Action | Rows |
| --- | --- | --- | --- | ---: |
| 0 | Schema: unique ids, known tasks, one prompt per task (same as test) | asserts | none | 0 |
| 1 | **Test leakage**: identical to a test item (12), identical after case/punctuation/whitespace normalisation (6), same message apart from greeting/sign-off/contact details (31) | 3-level text match against `test.jsonl`, plus entity-fingerprint paraphrase check (0 extra found, see Q2) | removed | **49** |
| 2 | Empty response | `response.strip() == ""` | removed | 15 |
| 3 | Refusal / boilerplate ("I am unable to provide that information.", "As an AI language model…") | regex; every task is answerable | removed | 15 |
| 4a | Non-English intent label (`cancelar_pedido`, `bestellstatus`, `probleme_technique`…) | label not in the 8 intents; fixed mapping, cross-checked with the checker | fixed | 16 |
| 4b | Non-English JSON keys in extraction (`produkt/menge/stadt/lieferdatum`, Spanish and French versions) | key set ≠ the 4 required keys | fixed (keys renamed) | 17 |
| 4c | Non-English math answer ("Die Antwort ist…", "La réponse est…") with no working and no `Answer:` line | regex on the last line | removed | 16 |
| 5 | **Truncated output**: JSON cut off mid-object (extraction 20, tool_call 20), math cut off before `Answer:` (20) | `json.loads` fails / last line is not `Answer: <number>` | removed | 60 |
| 6a | **Wrong intent label** (e.g. "I want to cancel #C71126" → `speak_to_agent`; "is the desk lamp available in black?" → `technical_issue`) | intent checker | fixed | 20 |
| 6b | **Extraction value wrong**: `delivery_date` (11: day/month swapped, ±1 day), `quantity` (9: off by one, 8→18) | extraction checker | fixed (field) | 20 |
| 6c | **Wrong tool**: `get_order_status` called with weather arguments and vice versa | tool checker | fixed | 8 |
| 6d | **Currencies swapped** (`"Convert 88 USD to AED"` → `from: AED, to: USD`) | tool checker | fixed | 7 |
| 6e | **12h→24h time wrong** (`4:30 pm` → `04:30`, `15:45` → `03:45`) | tool checker | fixed | 5 |
| 6f | **Wrong arithmetic** in math working (`50 / 500 x 100 = 20%`, `435 / 3 = 155`); the error carries into `Answer:` | math checker + re-evaluating every `a op b = c` line | removed | 20 |
| 7 | **PII** in the user message: emails, phone numbers, contact names | regex (`+`-prefixed numbers, emails, `Contact: <Name>`, `This is <Name>, you can reach`) | masked | 56 |
| 8a | Exact duplicate (same instruction and response) | hash after fixes | removed | 106 |
| 8b | Duplicate up to case/whitespace/punctuation | normalised hash after fixes | removed | 62 |
| 8c | Near-duplicate: same message, only greeting / sign-off / contact block differs ("Hi, …", "… Thanks.") | core-text hash after fixes | removed | 80 |
| 9 | Final verification: every kept row re-checked by its checker, no test overlap, canonical JSON, tool arguments match their signature | asserts | none | 0 |
| | **Kept** | | | **1,577** |

Full step table with rows in/out: [`reports/cleaning_report.md`](reports/cleaning_report.md).

**Why this order.**
- Leakage comes first because it is the one hard rule, and it is checked on the raw text.
- Missing or broken responses come next, before any content checks.
- Fixes come before deduplication. Two copies of a row, one with a wrong label and one right, only become identical after the fix. Deduplicating earlier would keep a corrupted copy.
- PII masking also comes before deduplication, so rows that differ only in contact details collapse together.

**After cleaning.**

| Task | Rows kept | Train / val |
| --- | ---: | --- |
| extraction | 446 | 401 / 45 |
| tool_call | 397 | 357 / 40 |
| math | 377 | 339 / 38 |
| intent | 357 | 321 / 36 |

Intent labels range from 32 (`product_question`) to 56 (`refund_request`).

**Split and chat format.** A 90/10 train/validation split, stratified by task, with seed 42. Deduplication already makes the messages unique, so no message appears in both splits. Each row is stored as `messages` plus a `text` field rendered with the **Qwen2.5 chat template** (default system prompt, user = `instruction`, assistant = `response`). `train.py` asserts that this text is identical to `tokenizer.apply_chat_template` for every row.

### What I chose not to fix
- **Input-side noise.** Some user messages are all lowercase, have double spaces, or are missing their final `?`. These are messages, not labels, and real users write like this, so the noise teaches robustness. The test set has the same kind of variation. Changing inputs would also make the training data less like what the model will see.
- **Mild intent class imbalance** (32–56 rows per class). This is not enough to justify reweighting or oversampling, which would duplicate rows I had just deduplicated.
- **The PII looks synthetic** (`example.org` domains, 555 numbers, UK drama-range numbers). I masked it anyway. A pipeline should not rely on PII being fake.

---

## B. Fine-tuning

| Setting | Value | Why |
| --- | --- | --- |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` | The suggested model, so results are comparable. Strong at JSON and following instructions for its size. Fits a T4 in fp16 with room to spare. |
| Method | LoRA (PEFT) on all attention + MLP projections (`q,k,v,o,gate,up,down`) | Adapting the MLPs as well as attention helps with output *formats*; still only ~1.2% of the parameters |
| Rank / alpha / dropout | r=16, alpha=32, dropout 0.05 | Plenty for four narrow, templated output formats; a higher rank adds capacity to overfit 1.4k rows |
| Learning rate | 2e-4, cosine, 5% warmup | Standard LoRA learning rate at this scale |
| Epochs | 2, **best checkpoint by validation loss** (eval every 10 steps) | A first run reached validation loss 0.006 after only 0.34 epochs (the formats are templated), so 3 epochs only added time and risk of overfitting. 2 epochs still show whether validation loss turns back up. |
| Batch | 4 × grad-accum 4 = 16 → 88 optimizer steps/epoch, 176 in total | Stable gradients with a small dataset. Per-device batch 4 because the fp32 logits over the 151,936-token vocabulary dominate memory (see the AI usage report) |
| Context length | 512 | The longest training row is 197 tokens including the system prompt (median 122; longest test prompt 152), so 512 never truncates; `train.py` counts truncated rows (0) |
| Loss | Assistant tokens only (prompt labels = -100); `<|im_end|>` is part of the target | Learn the answers, not to copy the prompts; learn to stop |
| Precision | **bf16 mixed precision, emulated on the T4** (frozen base in bf16, LoRA weights in fp32) | The plan was fp16, because the T4 has no native bf16. But `torch.cuda.is_bf16_supported()` returns True on a T4 in recent PyTorch (it counts software emulation), so the script picked bf16. The run is numerically fine but slow (~14 s/step). Testing compute capability ≥ 8 would have chosen native fp16 and roughly halved the time. Reported as it actually ran. |
| Seed | 42 (data order, LoRA init, dropout) | |

**Run record** (from [`outputs/qwen2.5-1.5b-lora/training_summary.json`](outputs/qwen2.5-1.5b-lora/training_summary.json)):

| | |
| --- | --- |
| GPU | Tesla T4 (14.56 GB usable), Colab free tier, one GPU |
| Peak memory | 7.59 GB allocated / 8.12 GB reserved |
| Training time | 2,504 s ≈ **41.7 min** for 176 steps (2 epochs) |
| Trainable parameters | 18,464,768 of 1,562,179,072 (**1.18%**) |
| Best checkpoint | **step 140** (epoch 1.6), validation loss **0.00244**; the last step (176) has the same 0.00244 |
| Mean training loss | 0.0253 (pulled up by the first ~20 steps) |
| Inference (200 items, batch 16) | base 478 s, fine-tuned 142 s |
| Software | Python 3.13, torch 2.14.1+cu130, transformers 4.51.3, peft 0.15.2 |

The cleaned data used on Colab is byte-identical to the documented data: all five sha256 checksums in `reports/cleaning_report.md` match. The adapter (`outputs/qwen2.5-1.5b-lora/adapter/`, 72 MB) is not committed; it can be rebuilt with the notebook.

![loss curve](results/loss_curve.png)

---

## C. Evaluation

**Protocol.** Both models answer all 200 test items with **the same prompt**: the test `instruction` as the only user message, with the default Qwen system prompt, exactly as in training. The base model is the same weights with the adapter switched off (`disable_adapter()`). Decoding is greedy with `repetition_penalty=1.0` and up to 256 new tokens. This overrides Qwen's default sampling settings so the run is deterministic. Raw outputs are in [`predictions.jsonl`](predictions.jsonl).

**Metric: strict exact match per task.**

| Task | A prediction is correct when… |
| --- | --- |
| intent | the reply, stripped, equals the label |
| extraction | the reply parses as JSON equal to the reference (all 4 fields, `quantity` is a number) |
| tool_call | the reply parses as JSON with the same tool and arguments |
| math | the `Answer:` line is within 0.01 of the reference |

Every task has exactly one correct answer, so a near-miss (a wrong order id, a total off by 5) is simply wrong. That is why I don't use BLEU/ROUGE-style overlap metrics, which would give near-misses partial credit. I also report a **lenient** score that forgives format slips (a label inside a sentence, JSON in ``` fences, a final number without `Answer:`), the rate of valid format, and per-field accuracy. Together these separate *format* errors from *understanding* errors.

**Uncertainty.** 95% bootstrap confidence intervals (10,000 resamples), a paired bootstrap interval for the fine-tuned − base difference, and an exact McNemar test on the items where the two models disagree. These are needed because 50 items per task means one item is worth 2 points.

### Results

| Task | n | Base strict % [95% CI] | Fine-tuned strict % [95% CI] | Diff (pp) [95% CI] | McNemar p (only-base / only-FT) | Base lenient % | FT lenient % | Base valid format % | FT valid format % |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| extraction | 50 | 0.0 [0.0, 0.0] | **100.0** [100.0, 100.0] | +100.0 [+100.0, +100.0] | <0.001 (0 / 50) | 26.0 | 100.0 | 0.0 | 100.0 |
| intent | 50 | 88.0 [78.0, 96.0] | **100.0** [100.0, 100.0] | +12.0 [+4.0, +22.0] | 0.031 (0 / 6) | 88.0 | 100.0 | 100.0 | 100.0 |
| math | 50 | 22.0 [12.0, 34.0] | **94.0** [86.0, 100.0] | +72.0 [+58.0, +84.0] | <0.001 (1 / 37) | 94.0 | 94.0 | 22.0 | 100.0 |
| tool_call | 50 | 86.0 [76.0, 94.0] | **100.0** [100.0, 100.0] | +14.0 [+6.0, +24.0] | 0.016 (0 / 7) | 96.0 | 100.0 | 90.0 | 100.0 |
| **overall** | 200 | **49.0** [42.0, 56.0] | **98.5** [96.5, 100.0] | **+49.5** [+42.5, +56.5] | <0.001 (1 / 100) | 76.0 | 98.5 | 53.0 | 100.0 |

Field accuracy (lenient parse): extraction product 26% → 100%, quantity / city / date 100% → 100%; tool_call tool name 100% → 100%, arguments 96% → 100%. Source: [`results/results_table.md`](results/results_table.md), [`results/metrics.json`](results/metrics.json). Re-scoring `predictions.jsonl` locally gives identical numbers.

**How to read it.** The headline gain (+49.5 points) is real, but most of it is **format and convention**, not new abilities. The strict vs lenient columns plus the hand check show this per task:

| Task | What fine-tuning actually changed |
| --- | --- |
| extraction | The base model never follows "Reply with JSON only": all 50 answers are in ``` fences with pretty-printed JSON. It also writes the product in the plural ("docking stations"). If the fences and the singular convention are forgiven, **48/50 base answers are right**. So the 0% → 100% gain is about the output contract and dataset conventions; extracting quantity, city and date was already there (100% field accuracy). |
| tool_call | 5 base answers are right but fenced. 2 are real errors: the base model invents currency codes ("SR" for SAR, "AE" for AED). Fine-tuning fixed both kinds. |
| intent | **The only genuine understanding gain** on the strict metric. The base model confuses intents in 6/50 (e.g. "tracking hasn't changed" → `refund_request`, "extra fee on my invoice" → `product_question`); the fine-tuned model gets 50/50. With n=50 this is significant at p=0.031, but not after a Bonferroni correction for 4 tasks (threshold 0.0125). Directionally clear, statistically modest. |
| math | **No gain in arithmetic.** Base and fine-tuned both get 47/50 by final number (lenient). One base "miss" is actually a lenient-metric false negative (see the hand check), so the base model is right 48/50 by content. Fine-tuning won on the required `Answer:` line format (22% → 100% valid), but **traded the base model's long step-by-step working for the short training format, and lost some arithmetic accuracy with it**. All 3 fine-tuned errors are on items the base model's long working got right or nearly right. |

Two side effects worth knowing: fine-tuned outputs are shorter (median 30 vs 46 tokens) and inference was **3.4× faster** (142 s vs 478 s for 200 items). And 11 base math answers were **cut off at the 256-token limit**. That slightly disadvantages the base model on lenient math, but not on strict, where it fails the format anyway.

### Hand check (30 items)
[`results/hand_check_sample.csv`](results/hand_check_sample.csv): 30 items stratified by task (8 intent / 8 extraction / 7 tool_call / 7 math, seed 42). For each one I read both outputs and judged correctness against the task's instruction. **The automatic strict score agreed with my judgement on 30/30 items, for both models.**

| What I saw | Count |
| --- | ---: |
| Base items that fail strict only because of format or convention (fences, plural product, no `Answer:` line) | 15 |
| Real base errors (wrong intent; truncated math) | 2 |
| Base `Answer: 843.2` vs reference 843.20, correctly accepted by the 0.01 tolerance | 1 |

So strict is correct *as a measure of following the instruction*, but it understates the base model's *content* ability. That's why the lenient column and the "how to read it" table above exist.

Outside the sample, while looking at errors, I found one **false negative in the lenient metric**. On te-0189 the base model's answer is correct (4800), but the lenient fallback takes the *last* number in the text, which was the "2" of "in 2 hours". I report it instead of changing the metric after seeing the results; the primary (strict) metric is unaffected.

### Errors the fine-tuned model made
The fine-tuned model got **only 3 of 200 items wrong**, so the 10 errors the brief asks for don't exist. I explain all 3 ([`results/finetuned_errors.csv`](results/finetuned_errors.csv)), then 7 of the most instructive **base-model** errors that fine-tuning fixed, clearly labelled, so the data/model/training analysis still covers 10 answers.

**All 3 fine-tuned errors (math):**

| id | Problem | Fine-tuned output | Correct | Cause |
| --- | --- | --- | --- | --- |
| te-0056 | dinner 214, 15% tip, 4 people | `214 x 1.15 = 244.10` → 61.03 | 246.10 → **61.53** | **Model** (multi-digit multiplication in one step) **+ data** (×1.15 is the rarest tip: 11 of 62 dinner rows; the short working format leaves no room to break the multiplication down). The next step is consistent with the wrong value, so the *procedure* was learned. Base model: correct. |
| te-0072 | average of 76, 97, 67 | `76 + 97 + 67 = 230` → 76.67 | 240 → **80** | **Model** (carry error, off by 10) **+ data signal ignored**: all 54 "average" training problems have whole-number answers, so 76.67 is a never-seen pattern that should have flagged the mistake. Base model: correct. |
| te-0104 | dinner 275, 15% tip, 7 people | `275 x 1.15 = 306.25` → 43.75 | 316.25 → **45.18** | **Model + data**: the same ×1.15 tens-digit carry error as te-0056; the division that follows is right for its wrong value. Base model: reached 45.18 but was cut off at 256 tokens. |

None of these is a **training** failure: the format is perfect, losses are low, and there's no sign of over- or under-fitting. The fix is in the data design: allow longer working that breaks multiplication down (e.g. `214 x 1.15 = 214 + 32.10 = 246.10`), add more ×1.15 and carry-heavy examples, or give the model a calculator tool. A 3B model would also help (Q3).

**7 base errors that fine-tuning fixed** (supplementary, so 10 answers are analysed in all):

| id | Base output | Correct | Cause → why fine-tuning fixed it |
| --- | --- | --- | --- |
| te-0018 | `refund_request` for "Tracking for #M85635 hasn't changed in 13 days" | `order_status` | **Model** (zero-shot label boundaries) → the training data teaches the label taxonomy |
| te-0102 | `product_question` for "extra fee on my invoice" | `billing_issue` | **Model** (same) |
| te-0071 | `"to": "SR"` for Saudi riyals | `SAR` | **Model** (invents an ISO code) → 113 currency rows teach the codes |
| te-0074 | `"from": "AE"` for UAE dirhams | `AED` | **Model** (same) |
| te-0006 | ``` fenced, `"product": "docking stations"` | compact, `docking station` | **Data convention** (singular product name, no fences): unknowable zero-shot, learned from the data |
| te-0132 | average of "31, 143 and 120" = **10,802** | 98 | **Model**: read "31, 143" as the number 31,143 (comma taken as a thousands separator) |
| te-0054 | long LaTeX working, cut off at `= 1197.` | 1197.90 | **Evaluation setting**: 256-token limit + verbose base style; the fine-tuned model's short format avoids it |

---

## D. Scale-up plan
See [`scale_up_plan.pdf`](scale_up_plan.pdf) (2 pages). The summary is in Q7 below.

---

## Answers to the questions

**1. Every problem found, how, how many rows; what I chose not to fix.** See the table in [§ A](#problems-found-in-pipeline-order). In short:

| Problem | Rows | Action |
| --- | ---: | --- |
| Test leakage | 49 | removed |
| Empty responses | 15 | removed |
| Refusals | 15 | removed |
| Non-English labels / keys | 33 | fixed |
| Non-English math | 16 | removed |
| Truncated outputs | 60 | removed |
| Wrong intent labels | 20 | fixed |
| Wrong extraction values | 20 | fixed |
| Tool-call errors (wrong tool 8, swapped currencies 7, wrong 24h time 5) | 20 | fixed |
| Wrong math | 20 | removed |
| PII | 56 | masked |
| Duplicates (exact 106, case/whitespace 62, near 80) | 248 | removed |

Most were found by comparing every row with a rule-based checker for its task, and the rest with format checks, regexes and hashing. I chose not to fix input-side noise (lowercase, extra spaces, missing `?`), because it is realistic user variation that also appears in the test set, and the mild intent class imbalance.

**2. Duplicates and train/test overlap; threshold; what it might miss.** I used three text levels, all on the same task:

| Level | Match rule |
| --- | --- |
| (1) exact | identical `instruction` |
| (2) normalised | identical after lowercasing and removing punctuation and extra whitespace |
| (3) core message | identical after also removing greetings ("Hi there,"), sign-offs ("Thanks.", "Please help.") and contact blocks |

Inside the training set, the same levels run *after* fixes and masking, keeping the earliest id. Against the test set they removed 12 + 6 + 31 = 49 rows.

I deliberately did **not** use a fuzzy similarity threshold. In templated data it can't tell a copy from a different example: the most similar train/test pair has a character-trigram Jaccard of 0.946 ("dinner costs **124**…" vs "dinner costs **129**…"), yet they are *different problems with different answers*. A threshold of 0.8 would flag 403 training rows, almost all of them legitimate. So the threshold is effectively "same content": every number, id, name, city and date must be equal.

To catch paraphrases (same request, different wording), I also compared **entity fingerprints** against the test references:

| Task | Fingerprint |
| --- | --- |
| extraction / tool_call | the same answer JSON |
| math | the same numbers and the same answer |
| intent | the same label and the same order ids |

This found **0** further leaks.

What it could still miss:
- A paraphrase that changes the wording *and* an entity.
- A translation of a test item.
- Intent messages with no entities, reworded beyond greetings and sign-offs ("connect me to support staff" vs "let me talk to staff").

Semantic matching with embeddings plus human review would be the next step at scale.

**3. Why this model, rank, learning rate, epochs and context length; what changes with 2× GPU memory.** See the table in [§ B](#b-fine-tuning):
- **Model:** the suggested 1.5B Instruct model is strong at following formats and fits the T4.
- **Rank:** r=16 / alpha=32 is enough for four templated formats without inviting overfitting.
- **Learning rate:** 2e-4 is the standard for LoRA.
- **Epochs:** 2 epochs, with the checkpoint chosen by validation loss. I first planned 3, but the first T4 run already had validation loss 0.006 at 0.34 epochs, so I cut it to 2.
- **Context length:** 512, because the longest example is 197 tokens.

With 2× GPU memory (e.g. an A100 40 GB or L4×2) I would:
- Train **Qwen2.5-3B-Instruct**, still within the ≤3B limit. It is stronger on multi-step arithmetic, where the 1.5B model is weakest.
- Train in bf16 instead of fp16 if the card supports it, for more stable mixed precision.
- Run a small sweep over r ∈ {8, 16, 32} and lr ∈ {1e-4, 2e-4} instead of a single run.

I would not lengthen the context, because the data doesn't need it.

**4. What the loss curves say; any overfitting?**
- **Fast convergence.** Validation loss falls from 0.077 (step 10) to 0.008 by step 20, about 0.2 epochs. The outputs are short and templated, so the model learns the formats almost at once.
- **Then a long plateau.** Validation loss drifts from ~0.004 to 0.0025 by step 100 and stays flat (0.00244–0.00256) for the whole second epoch.
- **Mild memorisation, no harmful overfitting.** In epoch 2 the training loss often drops below validation (as low as 0.0004 per logged batch; it's noisy because each point is a single batch of 16), so the model fits the training rows a little more tightly. But validation loss **never rises**: the best checkpoint (step 140, 0.00244) and the final step (176, 0.00244) are equal.
- **Conclusion.** About 1 epoch would have been enough. The second epoch bought nothing on validation, and selecting by validation loss protected against overfitting.
- **Low loss ≠ perfect accuracy.** A validation loss of 0.0024 still allows rare single-digit slips (the 3 math errors). One wrong digit in a short answer barely moves the average token loss, which is exactly why the test set is scored with exact match.

**5. Did fine-tuning help? Scores and confidence.** Yes.

| | Base | Fine-tuned |
| --- | --- | --- |
| Strict exact match | **49.0%** [42.0, 56.0] | **98.5%** [96.5, 100.0] |
| Difference | | **+49.5 points**, paired 95% CI [+42.5, +56.5] |

The McNemar test gives p < 0.001: on the 101 items where the models disagree, the fine-tuned model is right on 100. I'm **very confident the overall improvement is real**. Per task:
- **extraction (+100) and math (+72):** p < 0.001.
- **tool_call (+14, p = 0.016) and intent (+12, p = 0.031):** significant individually, but not after a Bonferroni correction for 4 tasks. With 50 items each, treat them as likely but not proven.

**What improved:** mostly following the output contract and the dataset's conventions (no fences, compact JSON, singular product names, an `Answer:` line, ISO codes), plus real gains in intent classification and currency codes. **Arithmetic did not improve** (47/50 by final number for both models). See [§ C](#results).

**6. 10 wrong answers: data, model or training?** The fine-tuned model has only **3** wrong answers out of 200, and I explain all of them in [§ C](#errors-the-fine-tuned-model-made). All three are math arithmetic slips (a carry error off by 10 in the first operation, with the later steps consistent). The cause is **model** capacity (a 1.5B model doing multi-digit arithmetic in one short step), made worse by **data** design: the short-working format, only 11 ×1.15 examples, and an ignored "averages are always whole numbers" signal. None is a **training** failure.

To still cover 10 answers, I analyse 7 base-model errors that fine-tuning fixed:

| Cause | Items |
| --- | --- |
| model: label boundaries | 2 intent |
| model: invented ISO codes | 2 currency |
| model: comma read as thousands separator | 1 math |
| data convention: singular product | 1 extraction |
| evaluation setting: 256-token limit | 1 math |

**7. Scale-up plan in brief.**
- **Training:** fine-tune GLM-5.3-Flash with **BF16 LoRA on a frozen base**, on 2 nodes of 8×H100 (or 1 node of 8×H200), with expert parallelism. Adapters go on attention and the shared expert; the router and routed experts stay frozen to protect expert load balance. The training data mixes the cleaned task data with 10–30% general replay data to prevent forgetting.
- **Back to production:** merge the adapter into the BF16 weights, then re-quantize to **W4A16 with the same llm-compressor GPTQ/AWQ recipe** as the current build. Calibrate on mixed in-domain and general data, making sure every expert receives calibration tokens.
- **Release checks:** task accuracy per task with confidence intervals (W4A16 within 1 pt of the BF16 model), JSON validity, KL divergence from BF16, general and safety benchmarks against the current production build, and vLLM latency and throughput on the 4×H100 production setup.
- **Rollout:** shadow traffic → canary → full rollout, with automatic rollback.
- **Rough cost:** about **$1–1.5k of GPU time** and **1–1.5 weeks** end to end. Engineering time and evaluation cost more than training.

**8. Where AI tools changed the result most; one case where the AI was wrong.** See the [AI usage report](#ai-usage-report).

---

## AI usage report

**Tool:** Claude Code (model: Claude Opus 5.5), used as a pair programmer in VS Code throughout the task. ⏳ *Edit this section to describe your own role and review accurately.*

| Area | What the AI did | What I did / checked |
| --- | --- | --- |
| Data profiling | Wrote exploratory scripts (template clustering, label distributions, JSON validity, PII and leakage scans) | ⏳ |
| Cleaning | Wrote `oracles.py` and `clean.py` | ⏳ e.g. read all 220 checker/label disagreements; decided the remove/fix/mask policy |
| Training and inference | Wrote `train.py`, `predict.py` and the notebook | ⏳ ran it on Colab; checked the loss curve |
| Evaluation | Wrote `evaluate.py` and `audit_test.py`; tested the scorer on synthetic predictions. After the run: read the 30 hand-check items and drafted the notes in `hand_check_sample.csv`, drafted the error analysis, and found the format-vs-content split (48/50 base extraction right by content), the 11 truncated base answers and the lenient-metric false negative (te-0189) | ⏳ e.g. checked the hand-check judgements and error explanations against the raw outputs |
| Scale-up plan | Drafted the plan and worked through the memory and cost arithmetic | ⏳ |

**Where AI changed the result most.** It turned the data into a set of templates with a **rule-based checker per task**. That changed the cleaning from "find broken formats" to "verify every answer". About 60 rows with *well-formed but wrong* content (swapped currencies, 12h/24h time errors, day/month swaps, wrong intent labels) would otherwise have stayed in the training data.

**Cases where the AI's output was wrong or not good enough, how I found out, and what changed:**
1. **Phone-number regex (data profiling).** The first PII scan flagged **832 rows** as containing phone numbers. Printing the matches showed they were mostly dates (`2026-04-16`) and arithmetic (`1716 - 257.40`). The pattern was changed to require a `+` international prefix, and the result checked by looking for leftover `@`, `+digits` and `(ddd)` patterns after masking (none left).
2. **Fuzzy-threshold leakage check.** The plan suggested a similarity threshold for near-duplicate leakage. Printing the most similar train/test pairs showed they were *different* problems (different numbers, different answers): a 0.8 threshold would have deleted 403 valid rows. It was replaced with content-level matching plus the entity-fingerprint paraphrase check (Q2).
3. **"471 HTML rows".** An early scan reported HTML in 471 rows. Those were all `tool_call` prompts, where `<name>` in the prompt text was matched as an HTML tag. This was spotted from the count matching the number of tool_call rows exactly, and the check was corrected (0 real HTML rows).
4. **Training configuration ran out of GPU memory on the T4.** The first configuration (per-device batch 8, eval batch 16) crashed with CUDA OOM at step 36 of 267, while allocating 896 MiB. That is the size of the fp32 logits for 8 sequences × ~190 tokens × the 151,936-token vocabulary. Evaluation also kept every batch's logits on the GPU, which left 2.8 GB fragmented, and steps slowed to ~10 s as the allocator thrashed. I found this from the Colab traceback. The fix: `prediction_loss_only=True`, per-device batch 4 × grad-accum 4 (same effective batch of 16, so the hyperparameters are unchanged), and `expandable_segments` in the CUDA allocator. The same log showed validation loss at 0.006 after 0.34 epochs, so I also cut the run from 3 epochs to 2.
5. **Wrong precision on the T4.** The training script picks bf16 when `torch.cuda.is_bf16_supported()` is True, expecting a T4 to fall back to fp16. Recent PyTorch returns True on a T4 because it counts software emulation, so the run trained in emulated bf16. The results are correct, but it took ~42 min instead of an estimated ~15–20. I found it from `"precision": "bf16"` in `training_summary.json` on a GPU type that has no bf16. I documented it rather than retrain; the code comment explains the correct test (compute capability ≥ 8).
6. **Evaluator crash.** The first per-field accuracy for `tool_call` assumed every tool has the same argument names, and crashed on synthetic predictions. It was changed to "tool name correct" plus "all arguments correct".

---

## Limitations and what is missing
- **Single run, no sweep.** One training run with fixed hyperparameters (seed 42); there was no time to try r ∈ {8, 32}, a lower LR or 1 epoch, or to measure seed variance.
- **Emulated bf16 on the T4** (see Part B): correct, but slower than necessary.
- **Strict scoring rewards conventions.** It includes conventions the base model couldn't know zero-shot (singular product names, compact JSON). This is intended (the reference is the contract), but it inflates the gap; the lenient column and the hand check quantify by how much.
- **Lenient math fallback** takes the last number in the text and can mis-read an answer (1 known false negative, te-0189). It's a diagnostic only.
- **256-token generation limit** truncated 11 verbose base math answers. It doesn't change strict results (those answers lack the `Answer:` line anyway).
- **Arithmetic is the remaining weakness** (3/50 math errors) and fine-tuning didn't fix it. A longer working format, more carry-heavy examples, a calculator tool or a 3B model are the next steps.
- **Fewer than 10 fine-tuned errors exist** (3), so the error analysis adds 7 base-model errors, clearly labelled.
- **50 test items per task** means each item is worth 2 points; per-task differences under ~15 points are within noise (see the CIs).
- The checkers depend on the templates. A new template or product would need a new rule; at scale, rows the checkers can't parse go to manual review (the code already writes these to `reports/review_*.csv`; this time there were none).
