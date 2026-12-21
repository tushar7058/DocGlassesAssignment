"""Strict JSON schema validation, ROUGE-L scoring, and evaluation reporting."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer

from src.data_processing import MISSING_FIELD_TEXT, REQUIRED_FIELDS

DECODING_CONFIG: dict[str, Any] = {
    "temperature": 0.0,
    "do_sample": False,
    "max_new_tokens": 512,
}


def validate_clinical_note_json(
    raw_output: str,
) -> tuple[bool, dict[str, str] | None, str | None]:
    """Validate raw model output as strict 5-key JSON without repairing."""
    try:
        parsed = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError) as exc:
        return False, None, f"json_decode_error: {exc}"

    if not isinstance(parsed, dict):
        return False, None, "not_a_json_object"

    expected_keys = set(REQUIRED_FIELDS)
    actual_keys = set(parsed.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        return False, None, f"schema_mismatch: missing={missing}, extra={extra}"

    for key in REQUIRED_FIELDS:
        if not isinstance(parsed[key], str):
            return False, None, f"non_string_value: {key}"

    return True, {k: parsed[k] for k in REQUIRED_FIELDS}, None


def serialize_note(note: dict[str, str]) -> str:
    """Serialize a 5-field clinical note in fixed key order for ROUGE-L."""
    return "\n".join(f"{field}: {note[field]}" for field in REQUIRED_FIELDS)


def evaluate_predictions(
    records: list[dict[str, Any]],
    raw_outputs: list[str],
    model_name: str,
    model_revision: str | None = None,
) -> dict[str, Any]:
    """Compute strict JSON validity, ROUGE-L (with raw fallback), and per-example details."""
    if len(records) != len(raw_outputs):
        raise ValueError(
            f"Length mismatch: {len(records)} records vs {len(raw_outputs)} outputs."
        )

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_version = importlib.metadata.version("rouge-score")

    valid_count = 0
    invalid_count = 0
    missing_field_total = 0
    valid_field_total = 0
    rouge_scores: list[float] = []
    per_example: list[dict[str, Any]] = []

    for rec, raw_out in zip(records, raw_outputs):
        ref_note = rec["target_note"]
        ref_text = serialize_note(ref_note)

        is_valid, parsed, error_reason = validate_clinical_note_json(raw_out)
        if is_valid and parsed is not None:
            valid_count += 1
            pred_text = serialize_note(parsed)
            valid_field_total += len(REQUIRED_FIELDS)
            missing_field_total += sum(
                1 for k in REQUIRED_FIELDS if parsed[k].strip() == MISSING_FIELD_TEXT
            )
        else:
            invalid_count += 1
            pred_text = raw_out.strip() if isinstance(raw_out, str) else ""

        rouge_l = scorer.score(ref_text, pred_text)["rougeL"].fmeasure
        rouge_scores.append(rouge_l)

        per_example.append(
            {
                "encounter_id": rec["encounter_id"],
                "valid_json": is_valid,
                "error_reason": error_reason,
                "rouge_l": round(rouge_l, 6),
                "raw_output": raw_out,
                "parsed_output": parsed,
            }
        )

    total = len(records)
    valid_rate = (valid_count / total) if total else 0.0
    mean_rouge_l = (sum(rouge_scores) / total) if total else 0.0
    missing_rate = (
        (missing_field_total / valid_field_total) if valid_field_total else None
    )

    return {
        "model_name": model_name,
        "model_revision": model_revision,
        "decoding_config": DECODING_CONFIG,
        "rouge_implementation": f"rouge-score=={rouge_version} (rougeL fmeasure, stemmer=True)",
        "invalid_json_fallback": "raw_output_against_serialized_reference",
        "total_examples": total,
        "valid_json_count": valid_count,
        "invalid_json_count": invalid_count,
        "valid_json_fraction": f"{valid_count}/{total}",
        "valid_json_rate": round(valid_rate, 6),
        "mean_rouge_l": round(mean_rouge_l, 6),
        "missing_field_rate_among_valid": (
            round(missing_rate, 6) if missing_rate is not None else None
        ),
        "per_example": per_example,
    }


def save_evaluation_section(
    results_path: Path,
    section_key: str,
    summary_and_details: dict[str, Any],
) -> None:
    """Persist evaluation metrics for a model run into results/evaluation_results.json."""
    results_path.parent.mkdir(parents=True, exist_ok=True)
    if results_path.exists() and results_path.read_text(encoding="utf-8").strip():
        existing = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        existing = {}

    existing[section_key] = summary_and_details
    results_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
