#!/usr/bin/env python3
"""Scaffold the docglasses-clinical-llm project directory structure."""

from __future__ import annotations

import argparse
import json
import stat
from pathlib import Path

PROJECT_NAME = "docglasses-clinical-llm"

DIRECTORIES = [
    "notebooks",
    "src",
    "deployment",
    "results",
]


def _minimal_notebook(title: str) -> str:
    """Return a valid minimal Jupyter notebook (nbformat 4) JSON string."""
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {title}\n"],
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(nb, indent=2) + "\n"


FILES: dict[str, str] = {
    # Notebooks
    "notebooks/01_dataset_preparation.ipynb": _minimal_notebook("01 - Dataset Preparation"),
    "notebooks/02_base_model_evaluation.ipynb": _minimal_notebook("02 - Base Model Evaluation"),
    "notebooks/03_qlora_finetuning.ipynb": _minimal_notebook("03 - QLoRA Fine-tuning"),
    "notebooks/04_model_evaluation.ipynb": _minimal_notebook("04 - Model Evaluation"),
    # Source modules
    "src/data_processing.py": '"""Dataset loading, cleaning, and formatting utilities."""\n',
    "src/evaluation.py": '"""Model evaluation metrics and hallucination analysis helpers."""\n',
    "src/inference.py": '"""Inference utilities for the fine-tuned clinical LLM."""\n',
    "src/server.py": '"""API server for serving clinical LLM predictions."""\n',
    # Deployment
    "deployment/convert_to_gguf.sh": (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        "# Convert fine-tuned Hugging Face model weights to GGUF format.\n"
    ),
    "deployment/Modelfile": (
        "# Ollama Modelfile for docglasses-clinical-llm\n"
        "FROM ./model.gguf\n"
    ),
    # Results
    "results/evaluation_results.json": "{}\n",
    "results/hallucination_analysis.md": "# Hallucination Analysis\n",
    "results/sample_outputs.json": "[]\n",
    # Root files
    "README.md": f"# {PROJECT_NAME}\n",
    "requirements.txt": "# Add project dependencies here\n",
    ".gitignore": (
        "__pycache__/\n"
        "*.py[cod]\n"
        ".ipynb_checkpoints/\n"
        ".venv/\n"
        "venv/\n"
        ".env\n"
        "*.gguf\n"
        "*.safetensors\n"
        "*.bin\n"
        ".DS_Store\n"
    ),
}

EXECUTABLE_FILES = {"deployment/convert_to_gguf.sh"}


def create_project_structure(base_dir: Path, overwrite: bool = False) -> None:
    """Create the project directories and starter files under ``base_dir``."""
    base_dir.mkdir(parents=True, exist_ok=True)

    for rel_dir in DIRECTORIES:
        (base_dir / rel_dir).mkdir(parents=True, exist_ok=True)

    for rel_path, content in FILES.items():
        target = base_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.exists() and not overwrite:
            print(f"Skipping existing file: {target}")
            continue

        target.write_text(content, encoding="utf-8")
        if rel_path in EXECUTABLE_FILES:
            mode = target.stat().st_mode
            target.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        print(f"Created: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Create the {PROJECT_NAME} project directory structure."
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=Path(PROJECT_NAME),
        help=f"Target root directory (default: ./{PROJECT_NAME})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files if they already exist.",
    )
    args = parser.parse_args()
    create_project_structure(args.path, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
