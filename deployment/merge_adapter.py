"""Merge the trained QLoRA adapter into its recorded full-precision base."""
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    adapter = Path("artifacts/qlora_adapter")
    destination = Path("artifacts/merged_model")
    run = json.loads((adapter / "training_telemetry.json").read_text())
    base = AutoModelForCausalLM.from_pretrained(
        run["base_model"], revision=run["base_model_revision"], dtype=torch.float16
    )
    model = PeftModel.from_pretrained(base, str(adapter))
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(destination)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(destination)


if __name__ == "__main__":
    main()
