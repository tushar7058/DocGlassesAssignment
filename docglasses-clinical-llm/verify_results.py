"""Re-score saved predictions on the pinned MTS-Dialog splits without a GPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data_processing import load_jsonl, prepare_mts_dialog
from src.evaluation import evaluate_predictions


def main():
    results = Path(__file__).resolve().parent / "results"
    manifest = json.loads((results / "split_manifest.json").read_text())
    runs = json.loads((results / "evaluation_results.json").read_text())
    with TemporaryDirectory() as folder:
        root = Path(folder)
        prepare_mts_dialog(root, root / "profile.json")
        if json.loads((root / "split_manifest.json").read_text()) != manifest:
            raise ValueError("Rebuilt splits differ from the submitted manifest")
        records = load_jsonl(root / "test.jsonl")

    ids = [row["encounter_id"] for row in records]
    if len(set(ids)) != len(ids) or len(ids) < 50:
        raise ValueError("Expected at least 50 distinct held-out encounters")
    for name in ("base_model", "finetuned_model"):
        run = runs[name]
        predictions = run["per_example"]
        if [row["encounter_id"] for row in predictions] != ids:
            raise ValueError(f"{name} predictions do not match test encounter order")
        scores = evaluate_predictions(
            records, [row["raw_output"] for row in predictions],
            run["model_name"], run["model_revision"],
        )
        for key in ("valid_json_count", "valid_json_rate", "mean_rouge_l", "per_example"):
            if scores[key] != run[key]:
                raise ValueError(f"{name} differs for {key}")
        print(f"{name}: {scores['valid_json_fraction']} valid, "
              f"ROUGE-L {scores['mean_rouge_l']:.6f}")


if __name__ == "__main__":
    main()
