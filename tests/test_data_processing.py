"""Unit tests for src/data_processing.py."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_processing import (
    MISSING_FIELD_TEXT,
    REQUIRED_FIELDS,
    build_messages,
    enforce_disjoint_splits,
    group_rows_to_encounters,
    prepare_mts_dialog,
)


def test_group_rows_merges_same_dialogue_and_fills_missing_fields():
    df = pd.DataFrame(
        [
            {
                "ID": 1,
                "section_header": "CC",
                "section_text": "Headache for 3 days.",
                "dialogue": "Doctor: What brings you in? Patient: Headache.",
            },
            {
                "ID": 2,
                "section_header": "PLAN",
                "section_text": "Hydration and rest.",
                "dialogue": "Doctor: What brings you in?  Patient: Headache.",
            },
        ]
    )
    records, stats = group_rows_to_encounters(df, "train")
    assert len(records) == 1
    assert stats["duplicate_rows_merged"] == 1
    note = records[0]["target_note"]
    assert tuple(note.keys()) == REQUIRED_FIELDS
    assert note["chief_complaint"] == "Headache for 3 days."
    assert note["plan"] == "Hydration and rest."
    assert note["history"] == MISSING_FIELD_TEXT
    assert note["medications"] == MISSING_FIELD_TEXT
    assert note["assessment"] == MISSING_FIELD_TEXT


def test_enforce_disjoint_splits_removes_overlap_and_checks_min_test():
    shared = {
        "encounter_id": "enc_shared",
        "dialogue": "D: Hi P: Hi",
        "target_note": {k: MISSING_FIELD_TEXT for k in REQUIRED_FIELDS},
    }
    test_recs = [
        {
            "encounter_id": f"enc_t_{i}",
            "dialogue": f"D: {i}",
            "target_note": {k: MISSING_FIELD_TEXT for k in REQUIRED_FIELDS},
        }
        for i in range(50)
    ]
    test_recs[0] = shared

    cleaned, removed = enforce_disjoint_splits(
        {"train": [shared], "validation": [], "test": test_recs},
        min_test_size=50,
    )
    assert len(cleaned["test"]) == 50
    assert len(cleaned["train"]) == 0
    assert removed["train"] == 1


def test_enforce_disjoint_splits_raises_if_test_too_small():
    with pytest.raises(ValueError, match="fewer than 50"):
        enforce_disjoint_splits({"train": [], "validation": [], "test": []}, min_test_size=50)


def test_prepare_mts_dialog_writes_jsonl_and_profile(tmp_path: Path):
    def make_df(prefix: str, n: int) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "ID": i,
                    "section_header": "GENHX",
                    "section_text": f"History {prefix} {i}",
                    "dialogue": f"Doctor: {prefix} {i}? Patient: Yes.",
                }
                for i in range(n)
            ]
        )

    profile = prepare_mts_dialog(
        output_dir=tmp_path / "processed",
        profile_path=tmp_path / "data_profile.json",
        raw_frames={
            "train": make_df("tr", 10),
            "validation": make_df("va", 5),
            "test": make_df("te", 50),
        },
    )
    assert profile["final_counts"] == {"train": 10, "validation": 5, "test": 50}
    assert (tmp_path / "processed" / "train.jsonl").exists()
    assert (tmp_path / "processed" / "validation.jsonl").exists()
    assert (tmp_path / "processed" / "test.jsonl").exists()
    assert (tmp_path / "processed" / "split_manifest.json").exists()
    assert (tmp_path / "data_profile.json").exists()


def test_build_messages_structure():
    msgs = build_messages("Doctor: Hi", {k: "x" for k in REQUIRED_FIELDS})
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert "Not mentioned in the conversation." in msgs[0]["content"]
