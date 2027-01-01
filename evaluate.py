"""Official evaluation script for Robust-PII-Dataset (Robust PII Detect Bench).

Computes Detection (Char-F2, Strict F1, Macro F1), Specificity (Decoy FPR_entity,
Decoy FPR_instance, Decoy Char-FPR, Clean Doc FPR), and the overall 65/35 weighted
harmonic-mean PII-Detect Score (0-100) under the Supported-Label Protocol (Coverage: X / 39).

Usage:
    python evaluate.py --predictions predictions.jsonl --label-map label_map.json
    python evaluate.py --predictions predictions.jsonl --label-map label_map.json --detailed --output-json results.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

DEFAULT_HF_DATASET = "kalyan-ks/Robust-PII-Dataset"
DEFAULT_SCORE_THRESHOLD = 0.5

ALL_39_LABELS: frozenset[str] = frozenset({
    "ADDRESS", "AGE", "AMOUNT", "BANK_ACCOUNT", "BANK_ROUTING",
    "BLOOD_TYPE", "CUSTOMER_ID", "DATE", "DATE_OF_BIRTH", "DEVICE_ID",
    "DIGITAL_WALLET", "DISABILITY_STATUS", "DRIVERS_LICENSE", "EDUCATIONAL_QUALIFICATION", "EMAIL",
    "ETHNICITY_RELIGION", "GENDER", "GEO_COORDINATES", "HEALTH_PLAN_ID", "INSTITUTIONAL_ID",
    "IP_ADDRESS", "LICENSE_PLATE", "MAC_ADDRESS", "MARITAL_STATUS", "MEDICAL_INFORMATION",
    "NATIONALITY", "NATIONAL_ID", "OCCUPATION", "PASSPORT", "PATIENT_ID",
    "PAYMENT_CARD", "PERSON", "PHONE", "PLACE_OF_BIRTH", "SECRET",
    "TAX_ID", "URL", "USERNAME", "VEHICLE_IDENTIFIER",
})


# =====================================================================
# Span Cleaning, Label Mapping & Merging Helpers
# =====================================================================
_BIOES_PREFIX_RE = re.compile(r"^(?:B|I|E|S)-", flags=re.IGNORECASE)
_MERGE_GAP_PATTERNS: dict[str, re.Pattern[str]] = {
    "PERSON": re.compile(r"^[ \t]*$"),
    "ADDRESS": re.compile(r"^[ \t]*(?:(?:[,\-]|\r?\n)[ \t]*)?$"),
    "DATE": re.compile(r"^[ \t]*(?:at[ \t]+|[T,\-][ \t]*)?$", flags=re.IGNORECASE),
    "AMOUNT": re.compile(r"^[ \t]*$"),
    "_WILDCARD_MASK": re.compile(r"^[ \t\-]*$"),
    "_DEFAULT": re.compile(r"^[ \t]*$"),
}
_INVERTED_NAME_COMMA_RE = re.compile(r"^[ \t]*,[ \t]+$")
_SURNAME_NATIVE_TAGS: set[str] = {"last_name", "LASTNAME", "LAST_NAME", "surname", "SURNAME"}
_GIVEN_NATIVE_TAGS: set[str] = {
    "first_name", "FIRSTNAME", "FIRST_NAME",
    "middle_name", "MIDDLENAME", "MIDDLE_NAME",
    "given_name", "GIVENNAME", "GIVEN_NAME",
}


def spans_overlap(
    text: str,
    pred_start: int,
    pred_end: int,
    target_start: int,
    target_end: int,
) -> bool:
    """Checks whether a predicted span and a target span (gold PII or decoy) share at least one non-whitespace character."""
    overlap_start = max(pred_start, target_start)
    overlap_end = min(pred_end, target_end)
    return overlap_start < overlap_end and not text[overlap_start:overlap_end].isspace()


def _can_merge_gap(label: str, gap_text: str) -> bool:
    """Check whether the separator text between two adjacent same-label spans allows merging."""
    if len(gap_text) > 8:
        return False
    pat = _MERGE_GAP_PATTERNS.get(label, _MERGE_GAP_PATTERNS["_DEFAULT"])
    return bool(pat.match(gap_text))


def _deduplicate_overlaps(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Union same-label overlapping spans and resolve cross-label sliding-window overlaps."""
    if len(spans) <= 1:
        return spans
    ordered = sorted(spans, key=lambda s: (s["start"], -(s["end"] - s["start"]), -s["score"]))
    resolved: list[dict[str, Any]] = []
    for cur in ordered:
        if not resolved:
            resolved.append(dict(cur))
            continue
        prev = resolved[-1]
        if cur["start"] < prev["end"]:
            if cur["label"] == prev["label"]:
                prev["end"] = max(prev["end"], cur["end"])
                prev["score"] = max(prev["score"], cur["score"])
            else:
                prev_len = prev["end"] - prev["start"]
                cur_len = cur["end"] - cur["start"]
                if (cur["score"], cur_len) > (prev["score"], prev_len):
                    resolved[-1] = dict(cur)
        else:
            resolved.append(dict(cur))
    return resolved


def map_and_merge_predictions(
    raw_spans: list[dict[str, Any]],
    text: str,
    schema_cfg: dict[str, Any],
    min_score: float | None = DEFAULT_SCORE_THRESHOLD,
) -> list[dict[str, Any]]:
    """Trim offsets, filter by confidence, map model tags to canonical labels, and merge split pieces."""
    text_len = len(text)
    norm: list[dict[str, Any]] = []
    for s in raw_spans:
        start = max(0, int(s["start"]))
        end = min(text_len, int(s["end"]))
        score = float(s.get("score", 1.0))
        if min_score is not None and score < min_score:
            continue
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            raw_lbl = s.get("label") or s.get("entity_group") or s.get("entity") or ""
            norm.append({
                "start": start,
                "end": end,
                "label": _BIOES_PREFIX_RE.sub("", str(raw_lbl).strip()),
                "score": score,
            })

    if not norm:
        return []

    direct_map: dict[str, str] = schema_cfg["direct_map"]
    sats: dict[str, str] = schema_cfg.get("satellites", {})
    wildcard_sats: dict[str, set[str]] = schema_cfg.get("wildcard_satellites", {})

    tagged: list[dict[str, Any]] = []
    for s in norm:
        lbl = s["label"]
        lbl_low, lbl_up = lbl.lower(), lbl.upper()
        if lbl in direct_map:
            tagged.append({**s, "label": direct_map[lbl], "raw_tags": [lbl], "is_sat": False, "wild_targets": None})
        elif lbl in sats:
            tagged.append({**s, "label": sats[lbl], "raw_tags": [lbl], "is_sat": True, "wild_targets": None})
        elif lbl in wildcard_sats:
            tagged.append({**s, "label": "_WILDCARD", "raw_tags": [lbl], "is_sat": True, "wild_targets": wildcard_sats[lbl]})
        elif lbl_low in direct_map:
            tagged.append({**s, "label": direct_map[lbl_low], "raw_tags": [lbl_low], "is_sat": False, "wild_targets": None})
        elif lbl_up in direct_map:
            tagged.append({**s, "label": direct_map[lbl_up], "raw_tags": [lbl_up], "is_sat": False, "wild_targets": None})
        elif lbl_low in sats:
            tagged.append({**s, "label": sats[lbl_low], "raw_tags": [lbl_low], "is_sat": True, "wild_targets": None})
        elif lbl_up in sats:
            tagged.append({**s, "label": sats[lbl_up], "raw_tags": [lbl_up], "is_sat": True, "wild_targets": None})
        elif lbl_up in wildcard_sats:
            tagged.append({**s, "label": "_WILDCARD", "raw_tags": [lbl_up], "is_sat": True, "wild_targets": wildcard_sats[lbl_up]})

    if not tagged:
        return []

    tagged.sort(key=lambda x: (x["start"], x["end"]))

    # Pass A: Merge adjacent/overlapping spans of the same canonical label (plus optional wildcard satellites)
    changed = True
    while changed:
        changed = False
        merged: list[dict[str, Any]] = []
        i = 0
        while i < len(tagged):
            cur = dict(tagged[i])
            if i + 1 < len(tagged):
                nxt = tagged[i + 1]
                gap_str = text[cur["end"]:nxt["start"]] if nxt["start"] > cur["end"] else ""
                same_lbl_ok = (
                    cur["label"] != "_WILDCARD"
                    and cur["label"] == nxt["label"]
                    and (not cur["is_sat"] or not nxt["is_sat"])
                    and (nxt["start"] <= cur["end"] or _can_merge_gap(cur["label"], gap_str))
                )
                wild_right_ok = (
                    not cur["is_sat"]
                    and nxt["wild_targets"] is not None
                    and cur["label"] in nxt["wild_targets"]
                    and (nxt["start"] <= cur["end"] or bool(_MERGE_GAP_PATTERNS["_WILDCARD_MASK"].match(gap_str)))
                )
                wild_left_ok = (
                    cur["wild_targets"] is not None
                    and not nxt["is_sat"]
                    and nxt["label"] in cur["wild_targets"]
                    and (nxt["start"] <= cur["end"] or bool(_MERGE_GAP_PATTERNS["_WILDCARD_MASK"].match(gap_str)))
                )
                if same_lbl_ok or wild_right_ok or wild_left_ok:
                    cur["label"] = nxt["label"] if wild_left_ok else cur["label"]
                    cur["end"] = max(cur["end"], nxt["end"])
                    cur["score"] = max(cur["score"], nxt["score"])
                    cur["raw_tags"] = cur["raw_tags"] + nxt["raw_tags"]
                    cur["is_sat"] = False
                    cur["wild_targets"] = None
                    merged.append(cur)
                    i += 2
                    changed = True
                    continue
            merged.append(cur)
            i += 1
        tagged = merged

    # Pass B: Merge inverted "Last, First" PERSON spans emitted by split-name models
    inv_merged: list[dict[str, Any]] = []
    i = 0
    while i < len(tagged):
        cur = dict(tagged[i])
        if i + 1 < len(tagged):
            nxt = tagged[i + 1]
            if (
                not cur["is_sat"]
                and not nxt["is_sat"]
                and cur["label"] == "PERSON"
                and nxt["label"] == "PERSON"
                and cur["end"] <= nxt["start"]
                and bool(_INVERTED_NAME_COMMA_RE.match(text[cur["end"]:nxt["start"]]))
                and all(t in _SURNAME_NATIVE_TAGS for t in cur["raw_tags"])
                and all(t in _GIVEN_NATIVE_TAGS for t in nxt["raw_tags"])
            ):
                cur["end"] = nxt["end"]
                cur["score"] = max(cur["score"], nxt["score"])
                cur["raw_tags"] = cur["raw_tags"] + nxt["raw_tags"]
                inv_merged.append(cur)
                i += 2
                continue
        inv_merged.append(cur)
        i += 1

    anchored = [
        {"start": s["start"], "end": s["end"], "label": s["label"], "score": s["score"]}
        for s in inv_merged
        if not s["is_sat"]
    ]
    return _deduplicate_overlaps(anchored)


# =====================================================================
# Official Robust PII Detect Bench Scorer
# =====================================================================
def build_schema_config(label_map: dict[str, Any] | None = None) -> dict[str, Any]:
    """Construct a scoring schema config from a user `label_map` dict (or 39-label identity default)."""
    if label_map is None:
        return {
            "direct_map": {lbl: lbl for lbl in ALL_39_LABELS},
            "satellites": {},
            "wildcard_satellites": {},
            "supported_labels": ALL_39_LABELS,
            "gold_rollup_map": None,
        }

    if "direct_map" in label_map and isinstance(label_map["direct_map"], dict):
        raw_direct = {k: v for k, v in label_map["direct_map"].items() if v}
        raw_sats = {k: v for k, v in label_map.get("satellites", {}).items() if v}
        raw_wild = {k: set(v) for k, v in label_map.get("wildcard_satellites", {}).items() if v}
        gold_rollup = label_map.get("gold_rollup_map")
    else:
        raw_direct = {k: v for k, v in label_map.items() if v}
        raw_sats = {}
        raw_wild = {}
        gold_rollup = None

    if gold_rollup is not None:
        invalid = set(gold_rollup.keys()) - ALL_39_LABELS
        if invalid:
            raise ValueError(f"gold_rollup_map keys must belong to ALL_39_LABELS; got invalid: {sorted(invalid)}")
        sup = frozenset(gold_rollup.keys())
    else:
        wild_targets = set().union(*raw_wild.values()) if raw_wild else set()
        invalid = (set(raw_direct.values()) | set(raw_sats.values()) | wild_targets) - ALL_39_LABELS
        if invalid:
            raise ValueError(f"label_map values must belong to ALL_39_LABELS; got invalid: {sorted(invalid)}")
        sup = frozenset(raw_direct.values())

    return {
        "direct_map": raw_direct,
        "satellites": {k: v for k, v in raw_sats.items() if v in sup},
        "wildcard_satellites": {k: (v & sup) for k, v in raw_wild.items() if (v & sup)},
        "supported_labels": sup,
        "gold_rollup_map": gold_rollup,
    }


def _score_nervaluate_spans(
    text: str,
    gold_spans: list[tuple[int, int, str]],
    pred_spans: list[tuple[int, int, str]],
) -> tuple[int, float, int]:
    """SemEval-2013 / `nervaluate` 1-to-1 exact-boundary, partial (0.5), and type-only credits."""
    if not gold_spans or not pred_spans:
        return 0, 0.0, 0
    used_g = [False] * len(gold_spans)
    used_p = [False] * len(pred_spans)
    exact_cor = 0
    partial_credit = 0.0
    type_cor = 0

    exact_pairs = [
        (1 if glbl == plbl else 0, gi, pi)
        for gi, (gs, ge, glbl) in enumerate(gold_spans)
        for pi, (ps, pe, plbl) in enumerate(pred_spans)
        if gs == ps and ge == pe
    ]
    exact_pairs.sort(key=lambda x: -x[0])
    for same_lbl, gi, pi in exact_pairs:
        if not used_g[gi] and not used_p[pi]:
            used_g[gi] = used_p[pi] = True
            exact_cor += 1
            partial_credit += 1.0
            if same_lbl:
                type_cor += 1

    overlap_pairs = []
    for gi, (gs, ge, glbl) in enumerate(gold_spans):
        if used_g[gi]:
            continue
        for pi, (ps, pe, plbl) in enumerate(pred_spans):
            if not used_p[pi] and spans_overlap(text, ps, pe, gs, ge):
                overlap_pairs.append((1 if glbl == plbl else 0, min(ge, pe) - max(gs, ps), gi, pi))
    overlap_pairs.sort(key=lambda x: (-x[0], -x[1]))
    for same_lbl, _, gi, pi in overlap_pairs:
        if not used_g[gi] and not used_p[pi]:
            used_g[gi] = used_p[pi] = True
            partial_credit += 0.5
            if same_lbl:
                type_cor += 1

    return exact_cor, partial_credit, type_cor


def evaluate_robust_pii(
    dataset: Iterable[dict[str, Any]],
    predictions_by_id: dict[str, list[dict[str, Any]]],
    label_map: dict[str, Any] | None = None,
    min_score: float | None = DEFAULT_SCORE_THRESHOLD,
    unsupported_gold_as_neutral: bool = True,
    return_breakdowns: bool = False,
) -> dict[str, Any]:
    """Compute Robust PII Detect Bench metrics under Supported-Label Filtering (`Coverage: X / 39`).

    Args:
        dataset: Iterable of `test` split records from `kalyan-ks/Robust-PII-Dataset`.
        predictions_by_id: Mapping `{instance_id: [{"start": int, "end": int, "label": str, ...}, ...]}`.
            Also accepts Hugging Face `"entity_group"` / `"entity"` keys, optional `"score"`, and `B-/I-/E-/S-` prefixes.
        label_map: Optional `{model_native_label: canonical_39_label}` dictionary mapping your detector's tags
            to `ALL_39_LABELS` (defaults to 1-to-1 identity mapping across all 39 canonical labels if `None`).
        min_score: Minimum confidence cutoff applied when prediction dicts include `"score"` (default `0.5`).
        unsupported_gold_as_neutral: Treat predictions hitting only unsupported real PII gold spans as neutral.
        return_breakdowns: Include per-label `Strict F1` and per-entity `Type A`/`Type B` decoy tables in output.

    Returns:
        Dictionary of headline and diagnostic benchmark metrics (`pii_detect_score`, `detection`,
        `specificity`, `char_f2`, `strict_f1`, `macro_f1`, `decoy_fpr_entity`, `decoy_fpr_instance`,
        `decoy_char_fpr`, `clean_doc_fpr`, etc.).
    """
    schema_cfg = build_schema_config(label_map=label_map)
    supported: set[str] = set(schema_cfg["supported_labels"])
    gold_rollup_map: dict[str, str] | None = schema_cfg.get("gold_rollup_map")
    eval_label_space: set[str] = set(gold_rollup_map.values()) if gold_rollup_map is not None else supported

    tp_char = fp_char = fn_char = tn_char = 0
    decoy_char_total = decoy_char_flagged = 0
    strict_tp = strict_fp = strict_fn = 0
    exact_cor_total = 0
    partial_credit_total = 0.0
    type_cor_total = 0
    per_label_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    decoy_docs = flagged_decoy_docs = decoys_total = decoys_hit = 0
    lookalike_decoy_docs = lookalike_flagged_docs = 0
    mixed_decoy_docs = mixed_flagged_docs = 0
    mode_total: dict[str, int] = defaultdict(int)
    mode_flagged: dict[str, int] = defaultdict(int)
    type_planted: dict[str, int] = defaultdict(int)
    type_hits: dict[str, int] = defaultdict(int)
    entity_planted: dict[tuple[str, str], int] = defaultdict(int)
    entity_hits: dict[tuple[str, str], int] = defaultdict(int)
    clean_docs = clean_flagged = 0
    unplanted_background_fp = 0
    total_all_gold_spans = 0
    total_supported_gold_spans = 0
    total_mapped_preds = 0
    num_docs = 0

    for row in dataset:
        num_docs += 1
        text = row["text"]
        n = len(text)
        polarity = row["pii_presence"]
        d_mode = row.get("decoy_mode", "none")
        all_gold = row.get("spans", [])
        total_all_gold_spans += len(all_gold)

        gold = [
            (int(s["start"]), int(s["end"]), gold_rollup_map[s["label"]] if gold_rollup_map is not None else s["label"])
            for s in all_gold
            if s["label"] in supported
        ]
        unsup_gold = [(int(s["start"]), int(s["end"])) for s in all_gold if s["label"] not in supported]
        decoys = [d for d in row.get("decoy_spans", []) if d["decoy_label"] in supported]

        mapped_preds = map_and_merge_predictions(
            predictions_by_id.get(row["id"], []),
            text,
            schema_cfg,
            min_score=min_score,
        )
        raw_preds = [(p["start"], p["end"], p["label"]) for p in mapped_preds if p["label"] in eval_label_space]

        # Neutral ignore-zone for predictions hitting only unsupported real PII gold spans
        if unsupported_gold_as_neutral and unsup_gold:
            preds = []
            for ps, pe, plbl in raw_preds:
                if any(spans_overlap(text, ps, pe, us, ue) for us, ue in unsup_gold):
                    if not any(spans_overlap(text, ps, pe, gs, ge) for gs, ge, _ in gold) and not any(
                        spans_overlap(text, ps, pe, int(d["start"]), int(d["end"])) for d in decoys
                    ):
                        continue
                preds.append((ps, pe, plbl))
        else:
            preds = raw_preds

        total_supported_gold_spans += len(gold)
        total_mapped_preds += len(preds)

        if polarity == "PII_FREE_CLEAN":
            clean_docs += 1
            if preds:
                clean_flagged += 1

        # 1. Character-level binary masking masks
        gold_mask = bytearray(n)
        for gs, ge, _ in gold:
            s_i, e_i = max(0, gs), min(n, ge)
            if s_i < e_i:
                gold_mask[s_i:e_i] = b"\x01" * (e_i - s_i)

        unsup_mask = bytearray(n)
        if unsupported_gold_as_neutral and unsup_gold:
            for us, ue in unsup_gold:
                s_i, e_i = max(0, us), min(n, ue)
                for idx in range(s_i, e_i):
                    if not gold_mask[idx]:
                        unsup_mask[idx] = 1

        pred_mask = bytearray(n)
        for ps, pe, _ in preds:
            s_i, e_i = max(0, ps), min(n, pe)
            if s_i < e_i:
                pred_mask[s_i:e_i] = b"\x01" * (e_i - s_i)

        for gm, um, pm in zip(gold_mask, unsup_mask, pred_mask):
            if gm:
                if pm:
                    tp_char += 1
                else:
                    fn_char += 1
            elif not um:
                if pm:
                    fp_char += 1
                else:
                    tn_char += 1

        # 2. Strict typed entity-level exact match
        gc, pc = Counter(gold), Counter(preds)
        for (_, _, lbl), cnt in (gc & pc).items():
            strict_tp += cnt
            per_label_counts[lbl]["tp"] += cnt
        for (_, _, lbl), cnt in (pc - gc).items():
            strict_fp += cnt
            per_label_counts[lbl]["fp"] += cnt
        for (_, _, lbl), cnt in (gc - pc).items():
            strict_fn += cnt
            per_label_counts[lbl]["fn"] += cnt

        # 3. SemEval-2013 / nervaluate boundary & partial overlap diagnostics
        ex_cor, par_cred, typ_cor = _score_nervaluate_spans(text, gold, preds)
        exact_cor_total += ex_cor
        partial_credit_total += par_cred
        type_cor_total += typ_cor

        # 4. Planted decoy false-positive metrics (1-to-many split guardrail)
        if decoys:
            decoy_docs += 1
            mode_total[d_mode] += 1
            decoy_mask = bytearray(n)
            doc_hit = False
            for d in decoys:
                ds, de = max(0, int(d["start"])), min(n, int(d["end"]))
                if ds < de:
                    decoy_mask[ds:de] = b"\x01" * (de - ds)
                dt, dl = d["decoy_type"], d["decoy_label"]
                type_planted[dt] += 1
                entity_planted[(dl, dt)] += 1
                if any(spans_overlap(text, ps, pe, ds, de) for ps, pe, _ in preds):
                    decoys_hit += 1
                    type_hits[dt] += 1
                    entity_hits[(dl, dt)] += 1
                    doc_hit = True
            if doc_hit:
                flagged_decoy_docs += 1
                mode_flagged[d_mode] += 1
            if polarity == "PII_FREE_LOOKALIKE":
                lookalike_decoy_docs += 1
                if doc_hit:
                    lookalike_flagged_docs += 1
            elif polarity == "PII_PRESENT_MIXED":
                mixed_decoy_docs += 1
                if doc_hit:
                    mixed_flagged_docs += 1
            decoys_total += len(decoys)
            decoy_char_total += sum(decoy_mask)
            decoy_char_flagged += sum(1 for dm, pm in zip(decoy_mask, pred_mask) if dm and pm)

        # 5. Unplanted background false alarms (touching neither real gold nor planted decoy)
        all_decoys_raw = row.get("decoy_spans", [])
        for ps, pe, _ in preds:
            ov_gold = any(spans_overlap(text, ps, pe, int(g["start"]), int(g["end"])) for g in all_gold)
            ov_dec = any(spans_overlap(text, ps, pe, int(d["start"]), int(d["end"])) for d in all_decoys_raw)
            if not ov_gold and not ov_dec:
                unplanted_background_fp += 1

    def _pct(num: float, den: float) -> float:
        return (num / den * 100.0) if den > 0 else 0.0

    char_r = _pct(tp_char, tp_char + fn_char)
    char_p = _pct(tp_char, tp_char + fp_char)
    char_f2 = (5.0 * char_p * char_r / (4.0 * char_p + char_r)) if (4.0 * char_p + char_r) > 0 else 0.0
    all_text_char_fpr = _pct(fp_char, fp_char + tn_char)
    strict_p = _pct(strict_tp, strict_tp + strict_fp)
    strict_r = _pct(strict_tp, strict_tp + strict_fn)
    strict_f1 = (2.0 * strict_p * strict_r / (strict_p + strict_r)) if (strict_p + strict_r) > 0 else 0.0

    ent_denom = (strict_tp + strict_fn) + (strict_tp + strict_fp)
    exact_boundary_f1 = (2.0 * exact_cor_total / ent_denom * 100.0) if ent_denom else 0.0
    partial_boundary_f1 = (2.0 * partial_credit_total / ent_denom * 100.0) if ent_denom else 0.0
    type_only_f1 = (2.0 * type_cor_total / ent_denom * 100.0) if ent_denom else 0.0

    per_label_detection: list[dict[str, Any]] = []
    macro_f1_vals: list[float] = []
    for lbl in sorted(eval_label_space):
        c = per_label_counts[lbl]
        lp = _pct(c["tp"], c["tp"] + c["fp"])
        lr = _pct(c["tp"], c["tp"] + c["fn"])
        lf1 = (2.0 * lp * lr / (lp + lr)) if (lp + lr) > 0 else 0.0
        sup_cnt = c["tp"] + c["fn"]
        if sup_cnt > 0:
            macro_f1_vals.append(lf1)
        per_label_detection.append({
            "label": lbl,
            "support": sup_cnt,
            "preds": c["tp"] + c["fp"],
            "tp": c["tp"],
            "precision": round(lp, 3),
            "recall": round(lr, 3),
            "strict_f1": round(lf1, 3),
        })
    macro_f1 = (sum(macro_f1_vals) / len(macro_f1_vals)) if macro_f1_vals else 0.0

    det = 0.55 * (char_f2 / 100.0) + 0.30 * (strict_f1 / 100.0) + 0.15 * (macro_f1 / 100.0)
    clean_doc_fpr = _pct(clean_flagged, clean_docs) if clean_docs > 0 else None

    if decoys_total > 0:
        decoy_fpr_ent = _pct(decoys_hit, decoys_total)
        decoy_fpr_inst = _pct(flagged_decoy_docs, decoy_docs)
        decoy_char_fpr = _pct(decoy_char_flagged, decoy_char_total)
        decoy_penalty = (
            0.45 * (decoy_fpr_ent / 100.0)
            + 0.20 * (decoy_fpr_inst / 100.0)
            + 0.15 * (decoy_char_fpr / 100.0)
        )
        penalty = (
            decoy_penalty + 0.20 * (clean_doc_fpr / 100.0)
            if clean_doc_fpr is not None
            else decoy_penalty / 0.80
        )
        spec = max(0.0, 1.0 - penalty)
        score = (100.0 * det * spec / (0.35 * det + 0.65 * spec)) if (det > 0 and spec > 0) else 0.0
    else:
        decoy_fpr_ent = decoy_fpr_inst = decoy_char_fpr = None
        spec = score = None

    opt_round = lambda v: round(v, 3) if v is not None else None
    result: dict[str, Any] = {
        "num_docs": num_docs,
        "coverage": f"{len(supported)} / 39",
        "gold_span_coverage": round(_pct(total_supported_gold_spans, total_all_gold_spans), 3),
        "supported_gold_spans": total_supported_gold_spans,
        "mapped_pred_spans": total_mapped_preds,
        "supported_decoy_docs": decoy_docs,
        "supported_decoys": decoys_total,
        "pii_detect_score": opt_round(score),
        "detection": round(det * 100.0, 3),
        "specificity": opt_round(spec * 100.0 if spec is not None else None),
        "char_f2": round(char_f2, 3),
        "char_recall": round(char_r, 3),
        "char_precision": round(char_p, 3),
        "strict_f1": round(strict_f1, 3),
        "strict_recall": round(strict_r, 3),
        "strict_precision": round(strict_p, 3),
        "macro_f1": round(macro_f1, 3),
        "decoy_fpr_entity": opt_round(decoy_fpr_ent),
        "decoy_fpr_entity_type_a": round(_pct(type_hits["A"], type_planted["A"]), 3) if type_planted["A"] else None,
        "decoy_fpr_entity_type_b": round(_pct(type_hits["B"], type_planted["B"]), 3) if type_planted["B"] else None,
        "decoy_fpr_instance": opt_round(decoy_fpr_inst),
        "decoy_fpr_inst_lookalike": round(_pct(lookalike_flagged_docs, lookalike_decoy_docs), 3) if lookalike_decoy_docs else None,
        "decoy_fpr_inst_mixed": round(_pct(mixed_flagged_docs, mixed_decoy_docs), 3) if mixed_decoy_docs else None,
        "decoy_fpr_inst_pure_a": round(_pct(mode_flagged["pure_type_a"], mode_total["pure_type_a"]), 3) if mode_total["pure_type_a"] else None,
        "decoy_fpr_inst_pure_b": round(_pct(mode_flagged["pure_type_b"], mode_total["pure_type_b"]), 3) if mode_total["pure_type_b"] else None,
        "decoy_fpr_inst_mixed_mode": round(_pct(mode_flagged["mixed"], mode_total["mixed"]), 3) if mode_total["mixed"] else None,
        "decoy_char_fpr": opt_round(decoy_char_fpr),
        "clean_doc_fpr": opt_round(clean_doc_fpr),
        "unplanted_background_fp": unplanted_background_fp,
        "exact_boundary_f1": round(exact_boundary_f1, 3),
        "partial_boundary_f1": round(partial_boundary_f1, 3),
        "type_only_f1": round(type_only_f1, 3),
        "all_text_char_fpr": round(all_text_char_fpr, 3),
    }

    if return_breakdowns:
        result["per_label_detection"] = per_label_detection
        result["per_entity_decoy_fpr"] = [
            {
                "label": dl,
                "decoy_type": dt,
                "planted": planted,
                "flagged": entity_hits[(dl, dt)],
                "decoy_fpr_entity": round(_pct(entity_hits[(dl, dt)], planted), 3),
            }
            for (dl, dt), planted in sorted(entity_planted.items())
        ]

    return result


# =====================================================================
# CLI Loader & Formatted Console Report
# =====================================================================
def load_predictions_file(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load predictions from JSONL (`{"id": ..., "pred_spans"|"predictions"|"spans": [...]}`) or JSON dict."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if text.startswith("{") and "\n" not in text:
        obj = json.loads(text)
        if "id" not in obj:
            return obj

    try:
        if text[0] == "{":
            first_line = text.splitlines()[0].strip()
            if not (first_line.startswith("{") and first_line.endswith("}")):
                return json.loads(text)
    except json.JSONDecodeError:
        pass

    preds: dict[str, list[dict[str, Any]]] = {}
    for line_num, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        inst_id = row["id"]
        spans = (
            row.get("pred_spans")
            if "pred_spans" in row
            else row.get("predictions")
            if "predictions" in row
            else row.get("spans")
        )
        if spans is None:
            raise ValueError(
                f"Line {line_num} in {file_path} must contain 'pred_spans', 'predictions', or 'spans'."
            )
        preds[inst_id] = spans
    return preds


def load_test_records(difficulty: str = "overall") -> list[dict[str, Any]]:
    """Load benchmark test records from Hugging Face Hub."""
    from datasets import load_dataset

    records = list(load_dataset(DEFAULT_HF_DATASET, split="test"))
    if difficulty != "overall":
        records = [r for r in records if r.get("difficulty_tier", r.get("l2_tier")) == difficulty]
    return records


def _fmt_pct(val: float | None) -> str:
    """Format an optional percentage value to three decimal places (or 'N/A' if None)."""
    return f"{val:.3f}%" if val is not None else "N/A"


def _print_report(results: dict[str, Any], detailed: bool = False) -> None:
    """Print a formatted console summary of benchmark results and optional per-label breakdowns."""
    score_str = f"{results['pii_detect_score']:.3f}" if results["pii_detect_score"] is not None else "N/A"
    print("=" * 68)
    print("Robust PII Detect Bench — Evaluation Summary")
    print("=" * 68)
    print(f"Evaluated Documents : {results['num_docs']:,}")
    print(f"Supported Coverage  : {results['coverage']}")
    print("-" * 68)
    print(f"PII-Detect Score ↑  : {score_str}")
    print(f"  Detection (65%) ↑ : {_fmt_pct(results['detection'])}")
    print(f"    Char-F2       ↑ : {_fmt_pct(results['char_f2'])}  (R: {_fmt_pct(results['char_recall'])} | P: {_fmt_pct(results['char_precision'])})")
    print(f"    Strict F1     ↑ : {_fmt_pct(results['strict_f1'])}  (R: {_fmt_pct(results['strict_recall'])} | P: {_fmt_pct(results['strict_precision'])})")
    print(f"    Macro F1      ↑ : {_fmt_pct(results['macro_f1'])}")
    print(f"  Specificity(35%)↑ : {_fmt_pct(results['specificity'])}")
    print(f"    Decoy FPR_ent ↓ : {_fmt_pct(results['decoy_fpr_entity'])}  (Type A: {_fmt_pct(results['decoy_fpr_entity_type_a'])} | Type B: {_fmt_pct(results['decoy_fpr_entity_type_b'])})")
    print(f"    Decoy FPR_inst↓ : {_fmt_pct(results['decoy_fpr_instance'])}")
    print(f"    Decoy Char-FPR↓ : {_fmt_pct(results['decoy_char_fpr'])}")
    print(f"    Clean Doc FPR ↓ : {_fmt_pct(results['clean_doc_fpr'])}")
    print("=" * 68)

    if detailed and "per_label_detection" in results:
        print("\nPer-Label Strict F1 Breakdown:")
        print(f"{'Label':<27} {'Support':>8} {'Preds':>8} {'TP':>8} {'Prec (%)':>10} {'Rec (%)':>10} {'F1 (%)':>10}")
        print("-" * 85)
        for row in results["per_label_detection"]:
            if row["support"] > 0 or row["preds"] > 0:
                print(
                    f"{row['label']:<27} {row['support']:>8} {row['preds']:>8} {row['tp']:>8} "
                    f"{row['precision']:>10.2f} {row['recall']:>10.2f} {row['strict_f1']:>10.2f}"
                )


def main() -> None:
    """Parse CLI arguments, run Robust PII Detect Bench evaluation, and display/save results."""
    parser = argparse.ArgumentParser(
        description="Evaluate PII detector predictions on Robust-PII-Dataset (Robust PII Detect Bench)."
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions JSONL ({'id': ..., 'pred_spans': [{'start', 'end', 'label', 'score'}]}) or JSON dict.",
    )
    parser.add_argument(
        "--label-map",
        default=None,
        help="Path to JSON file mapping your model's native labels to the 39 canonical PII labels.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SCORE_THRESHOLD,
        help="Minimum confidence threshold applied when prediction dicts contain 'score' (default: 0.5).",
    )
    parser.add_argument(
        "--difficulty",
        default="overall",
        choices=["overall", "easy", "medium", "hard"],
        help="Evaluate on overall test split or a specific difficulty tier (default: overall).",
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Print per-label Strict F1 breakdown and include detailed breakdowns in --output-json.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to save full evaluation metrics as JSON.",
    )
    args = parser.parse_args()

    label_map = json.loads(Path(args.label_map).read_text(encoding="utf-8")) if args.label_map else None
    records = load_test_records(difficulty=args.difficulty)
    predictions = load_predictions_file(args.predictions)

    results = evaluate_robust_pii(
        dataset=records,
        predictions_by_id=predictions,
        label_map=label_map,
        min_score=args.threshold,
        return_breakdowns=args.detailed,
    )
    _print_report(results, detailed=args.detailed)

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {args.output_json}")


if __name__ == "__main__":
    main()
