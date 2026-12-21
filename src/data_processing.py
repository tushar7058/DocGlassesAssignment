"""Dataset ingestion, encounter grouping, 5-field mapping, and prompt formatting."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_FIELDS: tuple[str, ...] = (
    "chief_complaint",
    "history",
    "medications",
    "assessment",
    "plan",
)

MISSING_FIELD_TEXT = "Not mentioned in the conversation."

DATASET_INFO: dict[str, str] = {
    "name": "MTS-Dialog",
    "source_url": "https://github.com/abachaa/MTS-Dialog",
    "commit_sha": "3ff0801933608d6f570468c13125125fb5cabdea",
    "licence": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
}

MTS_DIALOG_BASE_URL = (
    f"https://raw.githubusercontent.com/abachaa/MTS-Dialog/{DATASET_INFO['commit_sha']}/Main-Dataset"
)
MTS_DIALOG_FILES: dict[str, str] = {
    "train": "MTS-Dialog-TrainingSet.csv",
    "validation": "MTS-Dialog-ValidationSet.csv",
    "test": "MTS-Dialog-TestSet-1-MEDIQA-Chat-2023.csv",
}

SECTION_TO_FIELD: dict[str, str] = {
    "CC": "chief_complaint",
    "GENHX": "history",
    "FAM/SOCHX": "history",
    "PASTMEDICALHX": "history",
    "PASTSURGICAL": "history",
    "ROS": "history",
    "ALLERGY": "history",
    "GYNHX": "history",
    "OTHER_HISTORY": "history",
    "IMMUNIZATIONS": "history",
    "EXAM": "history",
    "LABS": "history",
    "IMAGING": "history",
    "EDCOURSE": "history",
    "MEDICATIONS": "medications",
    "ASSESSMENT": "assessment",
    "DIAGNOSIS": "assessment",
    "PLAN": "plan",
    "DISPOSITION": "plan",
    "PROCEDURES": "plan",
}

SYSTEM_PROMPT = (
    "You convert doctor-patient conversations into structured clinical notes.\n"
    "Use only information supported by the conversation.\n"
    "Do not diagnose, prescribe, or infer missing facts.\n"
    "Preserve uncertainty and explicit negations.\n"
    'For information not mentioned, write "Not mentioned in the conversation."\n'
    "Return only valid JSON with exactly these five string fields:\n"
    "chief_complaint, history, medications, assessment, plan."
)


def normalize_text(text: Any) -> str:
    """Normalize whitespace and line endings in dialogue or note text."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"[ \t]+", " ", cleaned)


def encounter_key(dialogue: str) -> str:
    """Compute a deterministic anonymized encounter ID from normalized dialogue."""
    norm = re.sub(r"\s+", " ", normalize_text(dialogue).lower()).strip()
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]
    return f"enc_{digest}"


def build_user_prompt(dialogue: str) -> str:
    """Build the standardized user prompt for a doctor-patient conversation."""
    return f"Create a structured clinical note from this conversation:\n\n{dialogue}"


def build_messages(
    dialogue: str,
    target_note: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages shared across training, evaluation, and local serving."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(dialogue)},
    ]
    if target_note is not None:
        ordered = {k: target_note[k] for k in REQUIRED_FIELDS}
        messages.append(
            {"role": "assistant", "content": json.dumps(ordered, ensure_ascii=False)}
        )
    return messages


def format_chat_text(
    tokenizer: Any,
    dialogue: str,
    target_note: dict[str, str] | None = None,
    add_generation_prompt: bool = False,
) -> str:
    """Render a conversation using the model's native tokenizer chat template."""
    messages = build_messages(dialogue, target_note=target_note)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def group_rows_to_encounters(
    df: pd.DataFrame,
    split_name: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Group section-level MTS-Dialog rows into canonical 5-field encounters."""
    stats = {
        "raw_rows": int(len(df)),
        "dropped_empty_dialogue": 0,
        "dropped_empty_section": 0,
        "unmapped_sections": 0,
        "duplicate_rows_merged": 0,
    }
    grouped: dict[str, dict[str, Any]] = {}
    field_buckets: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for _, row in df.iterrows():
        dialogue = normalize_text(row.get("dialogue"))
        if not dialogue:
            stats["dropped_empty_dialogue"] += 1
            continue

        section_header = normalize_text(row.get("section_header")).upper()
        section_text = normalize_text(row.get("section_text"))
        if not section_text:
            stats["dropped_empty_section"] += 1
            continue

        target_field = SECTION_TO_FIELD.get(section_header)
        if target_field is None:
            stats["unmapped_sections"] += 1
            target_field = "history"

        enc_id = encounter_key(dialogue)
        if enc_id in grouped:
            stats["duplicate_rows_merged"] += 1
        else:
            grouped[enc_id] = {
                "encounter_id": enc_id,
                "split": split_name,
                "source_ids": [],
                "source_sections": [],
                "dialogue": dialogue,
            }

        raw_id = row.get("ID")
        if raw_id is not None and not pd.isna(raw_id):
            grouped[enc_id]["source_ids"].append(str(raw_id))
        grouped[enc_id]["source_sections"].append(section_header)

        if section_text not in field_buckets[enc_id][target_field]:
            field_buckets[enc_id][target_field].append(section_text)

    records: list[dict[str, Any]] = []
    for enc_id, meta in grouped.items():
        buckets = field_buckets[enc_id]
        target_note = {
            field: " ".join(buckets[field]) if buckets[field] else MISSING_FIELD_TEXT
            for field in REQUIRED_FIELDS
        }
        records.append(
            {
                "encounter_id": meta["encounter_id"],
                "split": meta["split"],
                "source_ids": meta["source_ids"],
                "source_sections": meta["source_sections"],
                "dialogue": meta["dialogue"],
                "target_note": target_note,
            }
        )

    return records, stats


def enforce_disjoint_splits(
    splits: dict[str, list[dict[str, Any]]],
    min_test_size: int = 50,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Ensure zero encounter overlap across splits, prioritizing held-out test."""
    seen: set[str] = set()
    cleaned: dict[str, list[dict[str, Any]]] = {}
    removed_cross_split: dict[str, int] = {}

    for split_name in ("test", "validation", "train"):
        kept: list[dict[str, Any]] = []
        removed = 0
        for rec in splits.get(split_name, []):
            enc_id = rec["encounter_id"]
            if enc_id in seen:
                removed += 1
                continue
            seen.add(enc_id)
            kept.append(rec)
        cleaned[split_name] = kept
        removed_cross_split[split_name] = removed

    if len(cleaned["test"]) < min_test_size:
        raise ValueError(
            f"Test split has {len(cleaned['test'])} encounters, fewer than {min_test_size}."
        )

    return cleaned, removed_cross_split


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load records from a UTF-8 JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare_mts_dialog(
    output_dir: Path = Path("data/processed"),
    profile_path: Path = Path("results/data_profile.json"),
    raw_frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Download (or consume) MTS-Dialog splits, process, validate, and save JSONL."""
    if raw_frames is None:
        raw_frames = {
            split: pd.read_csv(f"{MTS_DIALOG_BASE_URL}/{filename}")
            for split, filename in MTS_DIALOG_FILES.items()
        }

    grouped_splits: dict[str, list[dict[str, Any]]] = {}
    split_stats: dict[str, dict[str, int]] = {}
    observed_sections: set[str] = set()

    for split_name, df in raw_frames.items():
        if "section_header" in df.columns:
            observed_sections.update(
                normalize_text(s).upper() for s in df["section_header"].dropna()
            )
        records, stats = group_rows_to_encounters(df, split_name)
        grouped_splits[split_name] = records
        split_stats[split_name] = stats

    disjoint_splits, cross_removed = enforce_disjoint_splits(grouped_splits)

    for split_name in ("train", "validation", "test"):
        write_jsonl(output_dir / f"{split_name}.jsonl", disjoint_splits[split_name])

    manifest = {
        split_name: [r["encounter_id"] for r in disjoint_splits[split_name]]
        for split_name in ("train", "validation", "test")
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    profile = {
        "dataset": DATASET_INFO,
        "observed_section_labels": sorted(observed_sections),
        "raw_rows_total": sum(s["raw_rows"] for s in split_stats.values()),
        "split_stats": split_stats,
        "cross_split_duplicates_removed": cross_removed,
        "final_counts": {k: len(v) for k, v in disjoint_splits.items()},
    }
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
