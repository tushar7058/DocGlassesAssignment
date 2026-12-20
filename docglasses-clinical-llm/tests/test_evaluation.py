"""Unit tests for src/evaluation.py."""

import json
from pathlib import Path

from src.data_processing import MISSING_FIELD_TEXT, REQUIRED_FIELDS
from src.evaluation import (
    evaluate_predictions,
    save_evaluation_section,
    validate_clinical_note_json,
)


def _sample_record(enc_id: str = "enc_1") -> dict:
    return {
        "encounter_id": enc_id,
        "dialogue": "Doctor: Headache? Patient: Yes, 3 days.",
        "target_note": {
            "chief_complaint": "Headache for 3 days.",
            "history": MISSING_FIELD_TEXT,
            "medications": MISSING_FIELD_TEXT,
            "assessment": MISSING_FIELD_TEXT,
            "plan": MISSING_FIELD_TEXT,
        },
    }


def test_validate_strict_accepts_exact_five_keys():
    payload = json.dumps({k: "ok" for k in REQUIRED_FIELDS})
    ok, parsed, err = validate_clinical_note_json(payload)
    assert ok is True
    assert err is None
    assert parsed == {k: "ok" for k in REQUIRED_FIELDS}


def test_validate_rejects_malformed_json_without_repair():
    ok, parsed, err = validate_clinical_note_json('```json\n{"chief_complaint": "x"}\n```')
    assert ok is False
    assert parsed is None
    assert err is not None and err.startswith("json_decode_error")


def test_validate_rejects_extra_keys_and_non_strings():
    extra = {k: "ok" for k in REQUIRED_FIELDS}
    extra["notes"] = "extra"
    ok, _, err = validate_clinical_note_json(json.dumps(extra))
    assert ok is False
    assert "schema_mismatch" in err

    non_str = {k: "ok" for k in REQUIRED_FIELDS}
    non_str["plan"] = ["step 1"]
    ok2, _, err2 = validate_clinical_note_json(json.dumps(non_str))
    assert ok2 is False
    assert "non_string_value" in err2


def test_evaluate_predictions_counts_validity_and_rouge_fallback(tmp_path: Path):
    records = [_sample_record("enc_1"), _sample_record("enc_2")]
    valid_json = json.dumps(records[0]["target_note"])
    invalid_raw = "chief_complaint: Headache for 3 days."

    res = evaluate_predictions(
        records=records,
        raw_outputs=[valid_json, invalid_raw],
        model_name="test-model",
        model_revision="rev1",
    )
    assert res["total_examples"] == 2
    assert res["valid_json_count"] == 1
    assert res["invalid_json_count"] == 1
    assert res["valid_json_fraction"] == "1/2"
    assert res["valid_json_rate"] == 0.5
    assert res["mean_rouge_l"] > 0.0

    out_file = tmp_path / "evaluation_results.json"
    save_evaluation_section(out_file, "base_model", res)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["base_model"]["valid_json_fraction"] == "1/2"
