# Robust-PII: Dataset, Benchmark, and Models for PII Detection

[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-kalyan--ks%2FRobust--PII--Dataset-yellow)](https://huggingface.co/datasets/kalyan-ks/Robust-PII-Dataset)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-Robust--PII--Guard%20(17M--380M)-yellow)](#robust-pii-guard-models)
[![Hugging Face Leaderboard](https://img.shields.io/badge/%F0%9F%A4%97%20Leaderboard-Robust--PII--Guard--Eval-orange)](https://huggingface.co/spaces/kalyan-ks/Robust-PII-Guard-Eval-Leaderboard)
[![Hugging Face Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-kalyan--ks%2FRobust--PII--Guard-blue)](https://huggingface.co/spaces/kalyan-ks/Robust-PII-Guard)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Language](https://img.shields.io/badge/Language-English%20(US%20%2B%20Intl)-lightgrey)](#considerations--limitations)

[**Dataset on Hugging Face**](https://huggingface.co/datasets/kalyan-ks/Robust-PII-Dataset) | [**Models**](#robust-pii-guard-models) | [**Live Leaderboard**](https://huggingface.co/spaces/kalyan-ks/Robust-PII-Guard-Eval-Leaderboard) | [**Live Demo**](https://huggingface.co/spaces/kalyan-ks/Robust-PII-Guard) | [**Quickstart**](#quickstart) | [**Dataset Structure**](#dataset-structure) | [**Evaluation Metrics**](#evaluation-metrics) | [**Leaderboard**](#pii-detectors-leaderboard) | [**Citation**](#citation)

---

## Overview

**Robust-PII-Dataset** is a large-scale English (`50% us` + `50% intl`) PII training and evaluation dataset comprising **56,200 documents** (**48,000** `train`, **3,200** `validation`, **5,000** blind OOD `test`), **171,116 real PII spans**, and **127,523 planted non-PII decoys** across **39 unified PII categories**. We also release **[Robust-PII-Guard](#robust-pii-guard-models)**, a family of 6 open-weights token-classification models (`17M`–`380M` parameters) trained on this corpus to detect and redact real personal data **without over-redacting benign look-alikes or clean text**.

Every split follows a stratified **4-Bucket Instance Polarity Architecture (`40 / 25 / 25 / 10`)**:

- **`PII_PRESENT_PURE` (40.0% — 22,480 docs):** Documents containing `1–12` real personal PII spans only (`decoy_spans = []`).
- **`PII_PRESENT_MIXED` (25.0% — 14,050 docs):** Documents interleaving real personal PII spans alongside planted non-PII decoys in the same context.
- **`PII_FREE_LOOKALIKE` (25.0% — 14,050 docs):** Zero-PII documents packed with `1–12` domain-matched non-PII decoys (`spans = []`).
- **`PII_FREE_CLEAN` (10.0% — 5,620 docs):** Clean baseline documents containing zero real PII and zero decoys (`spans = []`, `decoy_spans = []`).

Planted non-PII decoys span two complementary categories, namely **structural** and **contextual**:

- **Structural PII decoys (Type A — 60,328 spans across 24 format-eligible labels)** match the surface shape, character length, or regex pattern of real PII, but are not valid personal identifiers—for example, payment cards, IBANs, ABA routing codes, or SSNs guaranteed via a **26-scheme Checksum-Breaker** to fail mathematical validity checks, ICD-10 clinical codes (`F32.1`) that resemble patient IDs, order references (`ORD-4021928374-99182`), software versions (`core@17.2.0`), or common capitalized words (*Bill*, *May*, *Mark*) that look like person names.
- **Contextual PII decoys (Type B — 67,195 spans across all 39 labels)** are real, properly formatted values that belong to public, corporate, institutional, or inanimate entities rather than an individual person—for example, toll-free helplines (`1-800-935-9935`), corporate office addresses (*200 Wall Street Plaza, New York, NY 10005*), support emails (`noreply@irs.gov`), standard retail tariffs (`£45`), or building ages (*45 years*).

Across all three splits, **Robust-PII-Dataset** spans **100 strictly disjoint operational domains** (`65` Train / `10` Val-OOD / `25` Test-OOD), **800 scenarios**, **45 document types** (`33` Core / `4` Val-OOD / `8` Test-OOD), **61 difficulty patterns**, and an even **50.0% `us` / 50.0% `intl`** (`gb`, `ca`, `au`, `eu`, `apac`) geographic distribution.

---

## Why Robust-PII-Dataset?

Existing open PII datasets (`nvidia/Nemotron-PII`, `ai4privacy/pii-masking-400k`, `gretelai/gretel-pii-masking-en-v1`) suffer from key structural gaps. Auditing the `nvidia/Nemotron-PII` training corpus (`100,000` documents) reveals:

- **Near-100% PII-Present Rows & Scarce Decoys:** Almost every record contains PII (`99.99%`), with `0.00%` decoy-only documents, scarce incidental look-alikes (`~5.7%`), and virtually no clean zero-PII documents (`0.01%`).
- **Fragmented Sub-Tags & Non-PII Noise:** Unified entities are split into sub-tags (`first_name`/`last_name` instead of `PERSON`, `street_address`/`postcode` instead of `ADDRESS`), non-PII business terms (`company_name`) are labeled as PII, and automated spans suffer from boundary mismatches.
- **Severe Rare-Label Starvation:** Top-5 frequent labels consume `~40%` of spans while high-risk categories (`ssn`, `national_id`, `tax_id`, `cvv`, `api_key`) receive `< 0.8%` each.
- **Invalid Checksums & Heavy Value Reuse:** Synthetic IDs frequently populate random digits that fail real-world checksum rules (such as invalid payment cards, IBANs, and routing numbers), while `77%` of entity mentions repeat identical strings across rows.
- **Keyword Shortcuts & Missing Real-World Layouts:** Over `94%–97%` of core IDs sit next to explicit cue words (`SSN:`, `DOB:`) with `0%` partially masked PII, while multi-turn chats (`0.02%`), JSON/XML/SQL/logs (`< 0.6%`), multi-zone composite documents (`4.4%`), and ASR/OCR noise (`0.02%`) are barely represented.

As a result, detectors trained on existing open corpora miss triggerless or noisy real-world PII and exhibit severe **over-redaction** in production—mistakenly masking **46%–73%** of benign look-alikes and triggering false positives on **13%–87%** of completely clean documents. **Robust-PII-Dataset** fixes both under-detection and over-redaction by pairing valid PII (in varied value patterns, not just fixed patterns) with realistic Type A/B decoys and clean zero-PII documents across diverse document formats.

---

## Robust-PII-Guard Models

**Robust-PII-Guard** is a family of PII detection (`17M`–`380M` parameters) models fine-tuned on the 48,000-document `train` split (`79 BIO` tags across **39 unified PII categories**):

- **Top-Ranked Performance:** Ranks **#1–#6** on **Robust PII Detect Bench** (`86.71–97.40` `PII-Detect Score`), outperforming existing open-weights PII detectors (`43.56–65.91`) while keeping `Decoy FPR_entity` at **0.20%–1.60%** and `Clean Doc FPR` at **0.00%–2.40%**.
- **Multi-Format Local PII Detector:** Runs locally with zero external API calls across unstructured prose, multi-turn chats, clinical notes, forms, tables, and technical payloads (JSON, SQL, server logs) for LLM/RAG guardrails, log redaction, and dataset anonymization.

| Model | Params | PII-Detect Score (`↑`) | Clean Doc FPR (`↓`) | Recommended Use |
| :--- | :---: | :---: | :---: | :--- |
| [`kalyan-ks/Robust-PII-Guard-Large`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Large) | 380M | **97.40** | 0.00% | Maximum accuracy & `0.00%` clean-doc false alarms |
| [`kalyan-ks/Robust-PII-Guard-Small-V2`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Small-V2) | 61M | **96.39** | 1.80% | Best sub-100M accuracy-to-size tradeoff (`EdgeCoder / DeBERTa-v2`) |
| [`kalyan-ks/Robust-PII-Guard-Base`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Base) | 150M | **96.08** | 0.60% | Balanced production GPU / server deployment |
| [`kalyan-ks/Robust-PII-Guard-Tiny`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Tiny) | 31M | **94.36** | 1.80% | Best sub-50M lightweight local & edge deployment |
| [`kalyan-ks/Robust-PII-Guard-Small`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Small) | 68M | **91.55** | 1.40% | Compact ModernBERT local deployment |
| [`kalyan-ks/Robust-PII-Guard-Nano`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Nano) | 17M | **86.71** | 2.40% | High-throughput CPU, on-device, & edge pipelines |

> **Note:**
> - **`PII-Detect Score` (`0–100`, higher is better):** An overall score measuring both how accurately a model catches real PII and how well it avoids falsely flagging safe look-alikes or everyday text (see [Evaluation Metrics](#evaluation-metrics)).
> - **`Clean Doc FPR` (lower is better):** The percentage of completely clean documents (with no PII or look-alikes) where the model mistakenly flags PII (`0.00%` means zero false positives on clean text).

<details>
<summary><strong>Supported 39 Canonical PII Entity Categories</strong> (Dataset &amp; Models)</summary>

| Entity | Description |
| :--- | :--- |
| `ADDRESS` | Personal Street and Postal Address |
| `AGE` | Personal Age |
| `AMOUNT` | Personal Financial or Transaction Amount |
| `BANK_ACCOUNT` | Bank Account Number or IBAN |
| `BANK_ROUTING` | Bank Routing Number, Sort Code, BSB, or SWIFT / BIC Code |
| `BLOOD_TYPE` | Blood Type |
| `CUSTOMER_ID` | Customer, Policy, Loan, or Account Identifier |
| `DATE` | Personal Event or Transaction Date and Time |
| `DATE_OF_BIRTH` | Date of Birth |
| `DEVICE_ID` | Device Identifier (IMEI, IMSI, ICCID, or Hardware Serial) |
| `DIGITAL_WALLET` | Digital Wallet Handle or Cryptocurrency Address |
| `DISABILITY_STATUS` | Disability or Accommodation Status |
| `DRIVERS_LICENSE` | Driver's License Number |
| `EDUCATIONAL_QUALIFICATION` | Educational Degree or Qualification |
| `EMAIL` | Personal Email Address |
| `ETHNICITY_RELIGION` | Race, Ethnicity, or Religious Belief |
| `GENDER` | Gender |
| `GEO_COORDINATES` | Geographic Coordinates (Latitude / Longitude) |
| `HEALTH_PLAN_ID` | Health Plan or Insurance Beneficiary Number (Medicare, NHS, etc.) |
| `INSTITUTIONAL_ID` | Employee, Student, Military, or Professional License ID |
| `IP_ADDRESS` | IPv4 or IPv6 Address |
| `LICENSE_PLATE` | Vehicle License Plate Number |
| `MAC_ADDRESS` | MAC Address |
| `MARITAL_STATUS` | Marital Status |
| `MEDICAL_INFORMATION` | Medical Condition, Diagnosis, Medication, or Clinical Procedure |
| `NATIONALITY` | Nationality, Citizenship, or Immigration Status |
| `NATIONAL_ID` | National Identification Number (US SSN, UK NINO, CA SIN, etc.) |
| `OCCUPATION` | Job Title or Occupation |
| `PASSPORT` | Passport Number |
| `PATIENT_ID` | Medical Record or Patient Identifier (MRN) |
| `PAYMENT_CARD` | Credit or Debit Card Number |
| `PERSON` | Person's Name |
| `PHONE` | Phone or Fax Number |
| `PLACE_OF_BIRTH` | Place of Birth |
| `SECRET` | Password, API Key, PIN, CVV, OTP, or Security Answer |
| `TAX_ID` | Personal Tax Identification Number (ITIN, UTR, TFN, PTIN) |
| `URL` | Personal Profile or Authenticated Web URL |
| `USERNAME` | Username or Social Handle |
| `VEHICLE_IDENTIFIER` | Vehicle Identification Number (VIN) |

</details>

---

## Quickstart

### 1. Detect & Redact PII with `Robust-PII-Guard`

```bash
# transformers >= 5.20.0 is required for UltraBERT (Large / Base); sentencepiece + protobuf for EdgeCoder (Small-V2 / Tiny)
pip install -U "transformers>=5.20.0" torch sentencepiece protobuf
```

```python
from typing import Iterable, Optional
import torch
from transformers import AutoTokenizer, pipeline


class RobustPIIGuard:
    def __init__(
        self,
        model_id: str = "kalyan-ks/Robust-PII-Guard-Large",  # or -Small-V2, -Base, -Tiny, -Small, -Nano
        threshold: float = 0.5,
        max_length: int = 2048,
        stride: int = 128,
        device: Optional[int] = None,
    ):
        self.threshold = threshold
        if device is None:
            device = 0 if torch.cuda.is_available() else -1

        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        tokenizer.model_max_length = max_length
        tokenizer.model_input_names = ["input_ids", "attention_mask"]

        self.pipe = pipeline(
            "token-classification",
            model=model_id,
            tokenizer=tokenizer,
            aggregation_strategy="simple",
            stride=stride,
            device=device,
        )

    def detect(
        self,
        text: str,
        threshold: Optional[float] = None,
        labels: Optional[Iterable[str]] = None,
    ) -> list[dict]:
        active_threshold = self.threshold if threshold is None else threshold
        allowed_labels = set(labels) if labels is not None else None
        raw_spans = []

        for ent in self.pipe(text):
            label = ent["entity_group"]
            score = float(ent["score"])
            if score < active_threshold or (allowed_labels is not None and label not in allowed_labels):
                continue
            start, end = ent["start"], ent["end"]
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if start < end:
                raw_spans.append({
                    "label": label,
                    "text": text[start:end],
                    "start": start,
                    "end": end,
                    "score": round(score, 4),
                })

        merged = []
        for sp in sorted(raw_spans, key=lambda s: (s["start"], -(s["end"] - s["start"]), -s["score"])):
            if not merged or sp["start"] >= merged[-1]["end"]:
                merged.append(sp)
            elif sp["label"] == merged[-1]["label"] and sp["end"] > merged[-1]["end"]:
                merged[-1]["end"] = sp["end"]
                merged[-1]["text"] = text[merged[-1]["start"]:merged[-1]["end"]]
                merged[-1]["score"] = max(merged[-1]["score"], sp["score"])
        return merged

    def redact(
        self,
        text: str,
        mode: str = "label",
        mask_char: str = "*",
        threshold: Optional[float] = None,
        labels: Optional[Iterable[str]] = None,
    ) -> str:
        redacted = text
        for sp in reversed(self.detect(text, threshold=threshold, labels=labels)):
            if mode == "label":
                rep = f"[{sp['label']}]"
            elif mode == "redacted":
                rep = "[REDACTED]"
            elif mode == "mask":
                rep = mask_char * (sp["end"] - sp["start"])
            else:
                raise ValueError(f"Unsupported mode '{mode}'. Choose 'label', 'redacted', or 'mask'.")
            redacted = redacted[:sp["start"]] + rep + redacted[sp["end"]:]
        return redacted


guard = RobustPIIGuard("kalyan-ks/Robust-PII-Guard-Large", threshold=0.5)

# Real PII mixed with benign decoys (helpline + SOP ticket remain untouched)
text = (
    "Wire request submitted by Cynthia Boyce (DOB 05/22/1987, SSN 452-78-9104) from "
    "742 Evergreen Terrace, Austin, TX 78701. For wire desk questions call "
    "1-800-935-9935 or reference SOP ticket RMA-882910."
)
print(guard.detect(text))
print(guard.redact(text, mode="label"))
print(guard.redact(text, mode="mask", labels=["NATIONAL_ID", "DATE_OF_BIRTH"]))
```

### 2. Load the Dataset from Hugging Face

```bash
pip install datasets
```

```python
from datasets import load_dataset

# Load all splits (train: 48,000 | validation: 3,200 | test: 5,000)
dataset = load_dataset("kalyan-ks/Robust-PII-Dataset")
print(dataset)
# DatasetDict({
#     train: Dataset({
#         features: ['id', 'text', 'spans', 'decoy_spans', 'pii_presence',
#                    'difficulty_tier', 'locale', 'sub_locale', 'domain',
#                    'document_type', 'document_format', 'layout_composition',
#                    'decoy_mode'],
#         num_rows: 48000
#     }),
#     validation: Dataset({features: [...], num_rows: 3200}),
#     test: Dataset({features: [...], num_rows: 5000})
# })

# Note: Train token classifiers on `spans` (treating `decoy_spans` and clean text as "O"),
# and use `decoy_spans` during evaluation to measure Type A vs. Type B false-positive rates.
```

### 3. Evaluate Your Own PII Detector

Follow three steps to evaluate any token classifier, GLiNER span extractor, or custom PII detector on the 5,000-instance `test` split with [`evaluate.py`](./evaluate.py):

**Step 1 — Create Your Label Mapping (`label_map.json`):**

Map your detector's native entity tags to the corresponding subset of the **39 canonical PII labels**. Unmapped entity tags are automatically ignored, adjacent split pieces (such as `FIRST_NAME` + `LAST_NAME` → `PERSON`) are merged, and **`Coverage (X / 39)`** is inferred from your mapped target labels.

```json
{
  "FIRST_NAME": "PERSON",
  "LAST_NAME": "PERSON",
  "EMAIL_ADDRESS": "EMAIL",
  "PHONE_NUMBER": "PHONE",
  "SSN": "NATIONAL_ID",
  "CREDIT_CARD": "PAYMENT_CARD"
}
```

**Step 2 — Generate Predictions on the `test` Split (`predictions.jsonl`):**

Run your detector over the `test` split and save its raw character-offset predictions (`start`, `end`, native `label`, and optional confidence `score`) to `predictions.jsonl`:

```python
import json
from datasets import load_dataset

test_set = load_dataset("kalyan-ks/Robust-PII-Dataset", split="test")

with open("predictions.jsonl", "w", encoding="utf-8") as f:
    for row in test_set:
        # Replace `my_detector` with your predictor returning [{"start": int, "end": int, "label": str, "score": float}, ...]
        pred_spans = my_detector(row["text"])
        f.write(json.dumps({"id": row["id"], "pred_spans": pred_spans}) + "\n")
```

**Step 3 — Compute Benchmark Scores ([`evaluate.py`](./evaluate.py)):**

Run [`evaluate.py`](./evaluate.py) to compute **Detection** (`Char-F2`, `Strict F1`, `Macro F1`), **Specificity** (`Decoy FPR_entity`, `Decoy FPR_instance`, `Decoy Char-FPR`, `Clean Doc FPR`), and **`PII-Detect Score`**. Pass `--detailed` and `--output-json` to inspect per-label `Strict F1` in the console and save full metrics (including per-label detection and per-entity Type A/B decoy FPR breakdowns) to JSON:

```bash
# Standard evaluation summary
python evaluate.py --predictions predictions.jsonl --label-map label_map.json

# Detailed per-label breakdown + save full metrics and Type A/B decoy tables to JSON
python evaluate.py --predictions predictions.jsonl --label-map label_map.json --detailed --output-json results.json

# Optional: evaluate a specific difficulty tier (easy | medium | hard) or custom score threshold
python evaluate.py --predictions predictions.jsonl --label-map label_map.json --difficulty hard --threshold 0.5
```

---

## Dataset Structure

### Example Instance

An example record from the blind OOD `test` split (`PII_PRESENT_MIXED` polarity, `mixed` decoy mode):

```json
{
  "id": "pii_upd_test_04670",
  "text": "Clinician: Remote medication review for 9738936, chart flagged under F32.1. Please confirm the SSRI dose and stimulant titration. Patient: The SSRI is unchanged, and the stimulant dose rose last month. Clinician: Any sleep or mood changes since then? Patient: Sleep is shorter, mood scores are steady, and I am 35 years old. Clinician: Noted. We will keep the review open under the £45 standard tariff and recheck sleep scores in two weeks.",
  "spans": [
    {
      "start": 40,
      "end": 47,
      "label": "PATIENT_ID",
      "value": "9738936"
    },
    {
      "start": 311,
      "end": 323,
      "label": "AGE",
      "value": "35 years old"
    }
  ],
  "decoy_spans": [
    {
      "start": 69,
      "end": 74,
      "decoy_label": "PATIENT_ID",
      "decoy_type": "A",
      "value": "F32.1"
    },
    {
      "start": 382,
      "end": 385,
      "decoy_label": "AMOUNT",
      "decoy_type": "B",
      "value": "£45"
    }
  ],
  "pii_presence": "PII_PRESENT_MIXED",
  "difficulty_tier": "medium",
  "locale": "intl",
  "sub_locale": "gb",
  "domain": "mental_health",
  "document_type": "video_verification_call",
  "document_format": "dialogic_multi_turn",
  "layout_composition": "homogeneous",
  "decoy_mode": "mixed"
}
```

### Data Fields

- `id` *(string)*: Unique instance identifier (e.g., `pii_upd_train_00000`, `pii_upd_val_00000`, `pii_upd_test_00000`).
- `text` *(string)*: Raw document text.
- `spans` *(list of dicts)*: Character-offset annotations for real personal PII entities (`[]` on `PII_FREE_LOOKALIKE` and `PII_FREE_CLEAN` rows):
  - `start` *(int)*: Inclusive start character offset in `text`.
  - `end` *(int)*: Exclusive end character offset in `text`.
  - `label` *(string)*: One of 39 canonical PII entity categories.
  - `value` *(string)*: Exact surface substring matching `text[start:end]`.
- `decoy_spans` *(list of dicts)*: Character-offset annotations for planted non-PII decoys (`[]` on `PII_PRESENT_PURE` and `PII_FREE_CLEAN` rows; strictly disjoint from `spans`):
  - `start` *(int)*: Inclusive start character offset in `text`.
  - `end` *(int)*: Exclusive end character offset in `text`.
  - `decoy_label` *(string)*: Target PII label the decoy mimics (one of 39 canonical PII categories).
  - `decoy_type` *(string)*: `"A"` (structural / broken-checksum look-alike) or `"B"` (contextual public / corporate / inanimate entity).
  - `value` *(string)*: Exact surface substring matching `text[start:end]`.
- `pii_presence` *(string)*: Instance polarity bucket (`"PII_PRESENT_PURE"`, `"PII_PRESENT_MIXED"`, `"PII_FREE_LOOKALIKE"`, or `"PII_FREE_CLEAN"`).
- `difficulty_tier` *(string)*: Instance difficulty tier (`"easy"`, `"medium"`, or `"hard"`).
- `locale` *(string)*: Top-level geographic pool (`"us"` or `"intl"`).
- `sub_locale` *(string)*: Regional sub-locale (`"us"`, `"gb"`, `"ca"`, `"au"`, `"eu"`, or `"apac"`).
- `domain` *(string)*: Operational sector from 100 domain-disjoint industries (`65` Train / `10` Val-OOD / `25` Test-OOD).
- `document_type` *(string)*: One of 45 standardized document containers (`33` Core / `4` Val-OOD / `8` Test-OOD).
- `document_format` *(string)*: Primary visual layout style (`unstructured_prose`, `dialogic_multi_turn`, `hierarchical_outline`, `key_value_form`, `dense_microtext`, `wire_protocol`, `tabular_matrix`, or `monospaced_fixed_width`).
- `layout_composition` *(string)*: `"homogeneous"` or one of 4 multi-zone composite patterns (`composite_form_table`, `composite_dialogue_telemetry`, `composite_letter_outline`, `composite_narrative_table`).
- `decoy_mode` *(string)*: Decoy composition mode (`"pure_type_a"`, `"pure_type_b"`, `"mixed"`, or `"none"`).

### Data Splits & Distribution

Both `validation` and `test` evaluate **dual out-of-distribution (OOD) generalization** across **100% domain-disjoint industries/scenarios** (`65` Train [`520` scenarios] / `10` Val-OOD [`80` scenarios] / `25` Test-OOD [`200` scenarios]) and **held-out OOD document types** (`4` `VAL_OOD` types comprising `35.2%` of `validation`; `8` `TEST_OOD` types—one per `document_format`—comprising `39.8%` of `test`):

| Split | File | Instances | Real PII `spans` | Planted `decoy_spans` (`Type A` / `Type B`) |
| :--- | :--- | :---: | :---: | :---: |
| **`train`** | `train.jsonl` | 48,000 | 146,954 | 108,973 (51,579 / 57,394) |
| **`validation`** | `val.jsonl` | 3,200 | 9,755 | 7,178 (3,409 / 3,769) |
| **`test`** | `test.jsonl` | 5,000 | 14,407 | 11,372 (5,340 / 6,032) |
| **Total** | — | **56,200** | **171,116** | **127,523** (**60,328** / **67,195**) |

---

## Evaluation Metrics

In **Robust PII Detect Bench**, models are evaluated on the **5,000-instance blind OOD `test` split** (`14,407` real PII spans + `11,372` planted decoys + `500` clean zero-PII documents) at a uniform uncalibrated **`0.5` confidence threshold** under a fair **Supported-Label Protocol (`Coverage: X / 39`)**: each model is scored *only* on the subset `X` (`1 ≤ X ≤ 39`) of canonical PII labels it natively supports (merging split sub-tags like `first_name + last_name → PERSON`, grouping coarse umbrella-tag models into their native broad categories, and treating predictions on unsupported real PII spans as **neutral ignore-zones**).

### 1. Detection Pillar (65% Weight — Catching Real PII `↑`)

```math
\text{Detection} = 0.55 \cdot \text{Char-}F_2 + 0.30 \cdot \text{Strict-}F_1 + 0.15 \cdot \text{Macro-}F_1
```

- **`Char-F2` (`55%`):** Recall-weighted (β = 2) character-level PII masking quality across all 5,000 documents, prioritizing zero leaked secret characters while penalizing over-masking.
- **`Strict F1` (`30%`):** Micro-averaged exact character `[start, end)` boundary + mapped entity-type match.
- **`Macro F1` (`15%`):** Unweighted mean of per-label `Strict F1` across supported labels, giving rare high-risk categories (`SECRET`, `PASSPORT`, `BLOOD_TYPE`) equal weight alongside frequent labels (`PERSON`, `DATE`).

### 2. Specificity Pillar (35% Weight — Resisting Decoys & Clean Text `↑`)

```math
\text{Specificity} = 1 - \left(0.45 \cdot \text{Decoy FPR}_{\text{entity}} + 0.20 \cdot \text{Decoy FPR}_{\text{instance}} + 0.15 \cdot \text{Decoy Char-FPR} + 0.20 \cdot \text{Clean Doc FPR}\right)
```

- **`Decoy FPR_entity` (`45%`, `↓`):** Percentage of planted supported `decoy_spans` (`PII_PRESENT_MIXED` + `PII_FREE_LOOKALIKE`) falsely flagged by ≥ 1 non-whitespace overlapping prediction (each decoy counted at most once via a 1-to-many split guardrail).
- **`Decoy FPR_instance` (`20%`, `↓`):** Percentage of supported-decoy documents (`MIXED` + `LOOKALIKE` rows with ≥ 1 supported decoy) with ≥ 1 falsely flagged decoy.
- **`Decoy Char-FPR` (`15%`, `↓`):** Percentage of characters inside planted supported decoys falsely masked.
- **`Clean Doc FPR` (`20%`, `↓`):** Percentage of the `500` `PII_FREE_CLEAN` documents (zero PII, zero decoys) triggering ≥ 1 false positive.

### 3. Overall PII-Detect Score (Primary Ranking Metric `↑`)

```math
\text{PII-Detect Score} = 100 \times \frac{\text{Detection} \cdot \text{Specificity}}{0.35 \cdot \text{Detection} + 0.65 \cdot \text{Specificity}}
```

- **What it measures:** A `65 / 35` weighted harmonic mean (`0–100` scale) requiring strong real-PII detection and strong decoy/clean-traffic specificity simultaneously—collapsing toward `0` if a model either misses real PII (empty-prediction gaming) or blindly over-redacts decoys and clean documents.

---

## PII Detectors Leaderboard

We evaluated **22 dedicated open-weights PII detectors**—spanning our 6 fine-tuned `Robust-PII-Guard` models (`17M`–`380M`), industry PII classifiers, Nemotron/clinical/community token classifiers, and zero-shot GLiNER span extractors—across all 5,000 blind OOD `test` instances (explore interactive breakdowns and submit new models on the **[Live Leaderboard Space](https://huggingface.co/spaces/kalyan-ks/Robust-PII-Guard-Eval-Leaderboard)**):

| Rank | Model | Size | Coverage (`X/39`) | PII-Detect Score (`↑`) | Char-F<sub>2</sub> (`↑`) | Strict F<sub>1</sub> (`↑`) | Macro F<sub>1</sub> (`↑`) | Decoy FPR<sub>ent</sub> (`↓`) | Decoy FPR<sub>inst</sub> (`↓`) | Clean Doc FPR (`↓`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | [`kalyan-ks/Robust-PII-Guard-Large`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Large) | 380M | 39 / 39 | **97.40** | **98.84%** | **93.57%** | **91.73%** | **0.20%** | **0.80%** | **0.00%** |
| 2 | [`kalyan-ks/Robust-PII-Guard-Small-V2`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Small-V2) | 61M | 39 / 39 | **96.39** | 97.92% | 91.77% | 91.29% | 0.50% | 2.04% | 1.80% |
| 3 | [`kalyan-ks/Robust-PII-Guard-Base`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Base) | 150M | 39 / 39 | **96.08** | 97.88% | 90.89% | 89.13% | 0.51% | 1.96% | 0.60% |
| 4 | [`kalyan-ks/Robust-PII-Guard-Tiny`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Tiny) | 31M | 39 / 39 | **94.36** | 96.39% | 89.11% | 85.70% | 1.37% | 5.32% | 1.80% |
| 5 | [`kalyan-ks/Robust-PII-Guard-Small`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Small) | 68M | 39 / 39 | **91.55** | 95.05% | 81.74% | 77.32% | 1.24% | 5.04% | 1.40% |
| 6 | [`kalyan-ks/Robust-PII-Guard-Nano`](https://huggingface.co/kalyan-ks/Robust-PII-Guard-Nano) | 17M | 39 / 39 | **86.71** | 91.19% | 73.03% | 65.50% | 1.60% | 6.52% | 2.40% |
| 7 | `openai/privacy-filter` | ~1.5B/50M | 23 / 39 | **65.91** | 79.51% | 57.88% | 52.40% | 42.19% | 63.51% | 8.00% |
| 8 | `emretheus/callmedoe-pii` | 140M | 24 / 39 | **59.01** | 79.35% | 59.86% | 47.02% | 58.97% | 84.88% | 3.60% |
| 9 | `cisco-ai/pii-scanner` | 141M | 11 / 39 | **57.59** | 69.09% | 47.80% | 44.83% | 47.92% | 67.98% | 7.60% |
| 10 | `antoniogr7/pii-identifier-v0.1` | 149M | 31 / 39 | **55.32** | 72.81% | 40.02% | 36.22% | 46.02% | 80.07% | 22.00% |
| 11 | `Horizon-Labs/pii-redactor-small` | 141M | 27 / 39 | **53.61** | 76.70% | 40.24% | 36.63% | 58.95% | 88.75% | 10.60% |
| 12 | `OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1` | 434M | 31 / 39 | **53.39** | 74.59% | 36.67% | 38.80% | 54.18% | 84.41% | 22.60% |
| 13 | `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` | 44M | 31 / 39 | **52.92** | 74.66% | 33.91% | 34.49% | 51.84% | 83.15% | 25.20% |
| 14 | `Horizon-Labs/pii-redactor-base` | 308M | 27 / 39 | **52.49** | 78.89% | 38.12% | 34.20% | 63.02% | 90.77% | 11.20% |
| 15 | `perplexity-ai/PII-Tracer` | ~600M | 23 / 39 | **52.40** | 85.26% | 63.54% | 56.22% | 73.12% | 91.77% | 16.40% |
| 16 | `Protegrity/protegrity-pii` | 278M | 31 / 39 | **51.79** | 71.43% | 47.71% | 34.20% | 60.62% | 88.39% | 13.20% |
| 17 | `fastino/gliner2-privacy-filter-PII-multi` | ~307M | 39 / 39 | **51.64** | 64.09% | 51.14% | 42.89% | 48.85% | 81.92% | 54.00% |
| 18 | `kalyan-ks/ettin-68m-nemotron-pii` | 68M | 31 / 39 | **51.19** | 70.04% | 29.64% | 25.93% | 49.04% | 83.31% | 18.80% |
| 19 | `kalyan-ks/ettin-32m-nemotron-pii` | 32M | 31 / 39 | **49.34** | 67.19% | 27.10% | 23.84% | 47.62% | 81.49% | 26.80% |
| 20 | `OpenMed/privacy-filter-multilingual-v2` | ~1B/50M | 24 / 39 | **48.94** | 70.28% | 35.43% | 30.90% | 56.08% | 83.21% | 38.40% |
| 21 | `nvidia/gliner-PII` | ~570M | 39 / 39 | **43.60** | 65.82% | 34.49% | 44.24% | 55.17% | 86.80% | 82.00% |
| 22 | `knowledgator/gliner-stream-pii-v1.0` | ~600M | 39 / 39 | **43.56** | 64.93% | 39.43% | 37.43% | 53.91% | 88.12% | 86.60% |

### Key Insights

- **Training with decoys and clean text eliminates severe over-redaction:** Existing broad-coverage PII detectors (`≥ 25 / 39` labels) mistake roughly half of all decoys for real PII (`46.02%–63.02%`) and score only **43.56–55.32** (while narrower-schema baselines reach at most **65.91**), whereas models trained on **Robust-PII-Dataset** reach **86.71–97.40** across all `39 / 39` labels while keeping `Decoy FPR_entity` below **1.60%** and `Clean Doc FPR` at **0.00%–2.40%**.
- **Better data beats bigger models:** Our smallest `17M` model (`Robust-PII-Guard-Nano`, **86.71**) outperforms off-the-shelf PII models up to `1.5B` parameters, while our `61M` `Robust-PII-Guard-Small-V2` (**96.39**) even surpasses our `2.5x` larger `150M` `Base` model (**96.08**). On the exact same `68M` Ettin backbone, training on **Robust-PII-Dataset** instead of `Nemotron-PII` boosts `PII-Detect Score` by **+40.36 points** (`91.55` vs. `51.19`).
- **High recall alone is insufficient for production:** `perplexity-ai/PII-Tracer` achieves the highest `Char-F2` (`85.26%`) among existing models, yet trails `openai/privacy-filter` overall (`52.40` vs. `65.91`) because it falsely masks **73.12%** of benign decoys.
- **Zero-shot prompt flooding triggers clean-traffic false alarms:** Prompting zero-shot GLiNER models with all `39` categories provides full coverage out of the box, but falsely redacts **54.00%–86.60%** of `PII_FREE_CLEAN` documents containing zero PII.

---

## Considerations & Limitations

- **Language Scope:** All 56,200 documents and `Robust-PII-Guard` models target English (`50.0%` `us`, `50.0%` `intl` across `gb`, `ca`, `au`, `eu`, and `apac`); non-English languages and non-Latin scripts are not covered.
- **Model Inference & Thresholds:** All `Robust-PII-Guard` models were fine-tuned on sequences up to `2,048` tokens—use sliding-window inference (`max_length=2048`, `stride=128`, enabled by default in `RobustPIIGuard`) on longer documents. Native `UltraBERT` support (`Large` / `Base`) requires `transformers >= 5.20.0`, `EdgeCoder` / `DeBERTa-v2` models (`Small-V2` / `Tiny`) should prefer `bfloat16` or `float32` over `float16` for manual mixed-precision inference, and recall-critical workflows can lower `threshold` below the `0.5` benchmark default (or use each model's bundled `calibration_config.json`).
- **Coverage-Aware Benchmarking:** Under the Supported-Label Protocol, narrow-schema detectors (`X < 39`) are evaluated fairly on their supported label subset without penalty for out-of-schema entities, so `PII-Detect Score` should always be interpreted alongside `Coverage (X/39)`.
- **Synthetic Origin:** Contains zero real human PII; all entities, documents, and decoys are synthetically and procedurally generated and verified through 25+ checksum validators, a 26-scheme Checksum-Breaker, and cross-family LLM-as-a-Judge quality gates.

---

## License

The dataset, benchmark tooling, and all **Robust-PII-Guard** models are released under the [MIT License](https://opensource.org/licenses/MIT).

---

## Citation

If you use **Robust-PII-Dataset**, **Robust PII Detect Bench**, or the **Robust-PII-Guard** models in your research or production pipelines, please cite:

```bibtex
@misc{robust-pii-2026,
  title = {Robust-PII: Dataset, Benchmark, and Models for PII Detection},
  author = {Kalyan KS},
  year = {2026},
  publisher = {Hugging Face},
  url = {https://huggingface.co/collections/kalyan-ks/robust-pii-guard}
}
```
