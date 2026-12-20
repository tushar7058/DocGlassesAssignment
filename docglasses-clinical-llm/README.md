# DocGlasses AI — Clinical Note Generation with a Small Open-Weight LLM

An end-to-end, reproducible prototype that converts doctor–patient conversations into structured 5-field JSON clinical notes (`chief_complaint`, `history`, `medications`, `assessment`, `plan`) using `Qwen/Qwen2.5-1.5B-Instruct`, Unsloth 4-bit QLoRA fine-tuning, strict evaluation, and local GGUF `Q4_K_M` serving.

## Setup

### 1. Local Environment (Data Prep, Evaluation, Local Serving, Tests)

```bash
uv venv
uv pip install -r requirements.txt
pytest -v
```

### 2. Notebook Execution Order

1. `notebooks/01_dataset_preparation.ipynb` — Inspects `MTS-Dialog`, verifies licence & schema, groups by encounter, enforces zero cross-split leakage, and writes `data/processed/{train,validation,test}.jsonl` + `results/data_profile.json`.
2. `notebooks/02_base_model_evaluation.ipynb` (GPU / Colab) — Evaluates untouched `Qwen/Qwen2.5-1.5B-Instruct` on `data/processed/test.jsonl`.
3. `notebooks/03_qlora_finetuning.ipynb` (GPU / Colab T4) — Fine-tunes with Unsloth 4-bit NF4 QLoRA on `train.jsonl` only, saving adapter and telemetry to `artifacts/qlora_adapter/`.
4. `notebooks/04_model_evaluation.ipynb` (GPU / Colab) — Evaluates the fine-tuned adapter on the identical `test.jsonl` and decoding settings.

### 3. GGUF Conversion & Local Serving (`127.0.0.1`)

```bash
LLAMA_CPP_DIR=/path/to/llama.cpp ./deployment/convert_to_gguf.sh \
  artifacts/merged_model artifacts/gguf/clinical-notes

# Start llama-server on loopback only:
./llama-server -m artifacts/gguf/clinical-notes-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 4096

# Or via CLI client:
python main.py --dialogue "Doctor: What brings you in? Patient: Headache for three days."
```

## Verified Dataset Profile (`MTS-Dialog`)

| Item | Observed value |
|---|---|
| Source & commit | `https://github.com/abachaa/MTS-Dialog` (`3ff0801933608d6f570468c13125125fb5cabdea`) |
| Licence | CC BY 4.0 |
| Raw rows | 1,501 (1,201 train / 100 val / 200 test-1) |
| Final disjoint encounters | 1,496 (1,196 train / 100 validation / 200 test) |
| Deduplication | 2 intra-train rows merged; 3 cross-split duplicates removed from train |

## Results

> Fill after running `notebooks/02_base_model_evaluation.ipynb` and `notebooks/04_model_evaluation.ipynb` on a CUDA GPU.

| Metric | Base model | Fine-tuned model |
|---|---:|---:|
| Test examples | 200 | 200 |
| Valid JSON with all five fields | TODO | TODO |
| Mean ROUGE-L (`rouge-score==0.1.2`) | TODO | TODO |
| Peak VRAM | TODO | TODO |

## Safety and Intended Use

Educational prototype only; not a medical device and not suitable for clinical diagnosis or autonomous documentation. Uses public `MTS-Dialog` data only (CC BY 4.0).
