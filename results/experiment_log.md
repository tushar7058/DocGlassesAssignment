# Experiment log

## Environment and provenance

On 21 December 2026 the baseline ran on Apple MPS. Training and adapter evaluation ran in Google Colab on a Tesla T4 with 14.563 GB reported by Unsloth. The notebook records CUDA Toolkit 13.0, PyTorch 2.14.1+cu130, Triton 3.8.0, Unsloth 2026.12.13 and Transformers 5.18.0. The adapter records PEFT 0.22.0. Colab Python, TRL and bitsandbytes versions were not captured. Export and CPU serving ran locally on macOS arm64 with Python 3.14.6.

The baseline and merge used Qwen/Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Training telemetry records this upstream revision. Unsloth resolved the training base to `unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit`. Its separate revision was not recorded.

## Dataset

| Field | Actual value |
|---|---|
| Dataset | MTS-Dialog (`Main-Dataset`) |
| Source URL | https://github.com/abachaa/MTS-Dialog |
| Version / commit | `3ff0801933608d6f570468c13125125fb5cabdea` |
| Licence | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) |
| Download date | 2026-12-20 |
| Unique encounters | 1,496 (from 1,501 raw rows; 2 intra-train duplicates merged, 3 cross-split duplicates removed from train) |
| Train / validation / test | 1,196 / 100 / 200 |
| Split seed or official split | Official splits (`TrainingSet`, `ValidationSet`, `TestSet-1-MEDIQA-Chat-2023`) with encounter-level deduplication |
| Mapping rules | `CC`->`chief_complaint`; `GENHX`,`FAM/SOCHX`,`PASTMEDICALHX`,`PASTSURGICAL`,`ROS`,`ALLERGY`,`GYNHX`,`OTHER_HISTORY`,`IMMUNIZATIONS`,`EXAM`,`LABS`,`IMAGING`,`EDCOURSE`->`history`; `MEDICATIONS`->`medications`; `ASSESSMENT`,`DIAGNOSIS`->`assessment`; `PLAN`,`DISPOSITION`,`PROCEDURES`->`plan`. Unmentioned fields set to `"Not mentioned in the conversation."` |

## 21 December 2026 — Baseline and adapter evaluation

Both runs used the same 200 test IDs in identical order, the shared chat prompt in `src/data_processing.py` and greedy decoding with sampling disabled, temperature setting 0 and a 512-token output limit. Notebook 03 includes the evaluation also available in notebook 04.

| Run | Valid five-field JSON | Mean ROUGE-L | Generation time | Peak allocation |
|---|---:|---:|---:|---:|
| Base | 109/200 (54.5%) | 0.245028 | 1,710.03 s | Unrecorded on MPS |
| Adapter | 197/200 (98.5%) | 0.680491 | 365.88 s | 6,382.21 MiB |

Hardware differs, so these times cannot isolate the effect of fine-tuning. The scorer requires exactly five string fields. It averages stemmed ROUGE-L F1 over fixed-order field/value lines using rouge-score 0.1.2. Invalid predictions are scored as raw text. The fine-tuned model used the missing-information phrase in 80.10% of fields in valid notes. Repeated boilerplate can inflate overlap. Five paired errors received AI-assisted review. No clinical validation was performed.

## 21 December 2026 — QLoRA training

| Setting | Observed value |
|---|---|
| Training and validation | 1,196 and 100 encounters |
| Precision | 4-bit base, FP16 training on T4 |
| LoRA | Rank 16, alpha 16, dropout 0, no bias |
| Targets | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Schedule | 2 epochs, learning rate 0.0002, cosine, 10 warmup steps |
| Optimizer | paged_adamw_8bit, weight decay 0.01 |
| Batch | 2 per device × 4 accumulation steps × 1 GPU = 8 |
| Sequence limit and seed | 2,048 tokens, seed 42 |
| Wall time and training loss | 486.80 s, 1.041879 |
| Peak allocated and reserved | 7,407.68 and 7,786.00 MiB |
| Saved adapter | `artifacts/qlora_adapter/`, reloaded for generation |

## 21 December 2026 — Export and local inference

PEFT 0.22.0 merged the adapter with the upstream FP16 base using `merge_and_unload(safe_merge=True)`. llama.cpp `ca717f3052fc52acb9c0849df901ced6dab34150` converted the merged model to F16 GGUF (2.9 GiB) and quantized to Q4_K_M (940 MiB). After a 120-second F16 timeout, both models completed three loopback requests each with `--load-mode none`. All six passed the schema check. The smaller model misplaced supplements in history. Both lost vaccine status. See the README for the measured response.

## Time and scope

Baseline generation, training and adapter generation sum to 2,562.71 seconds (42 min 43 s rounded). This excludes preparation, analysis, export and writing. The developer estimates approximately 3 hours overall, including development and documentation.
