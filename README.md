# DocGlasses AI — Clinical Note Generation with a Small Open-Weight LLM

This project turns a short doctor–patient conversation into a five-field JSON note. I fine-tuned Qwen2.5-1.5B-Instruct with Unsloth QLoRA, evaluated both models on the same 200 MTS-Dialog encounters and served the merged model locally with llama.cpp.

**Start with [the recorded training and evaluation run](notebooks/03_qlora_finetuning.ipynb).** Valid notes increased from 109 to 197 out of 200. Mean ROUGE-L rose from 0.2450 to 0.6805. The [five invented facts](#five-invented-facts-in-fine-tuned-predictions) show where valid JSON still contained unsupported claims.

[Download the adapter](https://huggingface.co/tushark09/docglasses-qwen2.5-1.5b-qlora) · [Compare ten outputs](results/sample_outputs.json) · [Review the experiment log](results/experiment_log.md) · [See a local request and response](#measured-local-example)

## Notebook guide

| Step | Notebook | What to review |
|---|---|---|
| 01 | [Dataset preparation](notebooks/01_dataset_preparation.ipynb) | Source, field mapping, split sizes and overlap checks |
| 02 | [Base model evaluation](notebooks/02_base_model_evaluation.ipynb) | Baseline predictions and scores on Apple MPS |
| 03 | [QLoRA training and evaluation](notebooks/03_qlora_finetuning.ipynb) | Colab training losses, adapter reload, held-out scores and downloads |
| Optional | [Evaluate an existing adapter](notebooks/04_model_evaluation.ipynb) | Repeat the evaluation without training. The original results are in 03. |

## Setup

### 1. Local Environment (Data Prep, Evaluation, Local Serving, Tests)

```bash
git clone https://github.com/tushar7058/DocGlassesAssignment.git
cd DocGlassesAssignment
uv sync --frozen --inexact
uv pip install ipykernel
.venv/bin/python -m pytest -q
```

To check the submitted scores without a GPU, run the command below before regenerating predictions. It downloads the pinned public dataset to a temporary directory, checks split membership and test order, and re-scores all 400 saved predictions. It leaves the submitted results unchanged.

```bash
.venv/bin/python verify_results.py
```

#### Download the adapter without retraining

The adapter requires the Qwen2.5-1.5B-Instruct base model. Run this from the project directory after setup to get the exact adapter used for evaluation. Skip this step if you plan to train your own adapter in notebook 03.

```bash
.venv/bin/hf download tushark09/docglasses-qwen2.5-1.5b-qlora \
  --revision f028b4afff6581bd9403565f875f07cfd549ebd9 \
  --local-dir artifacts/qlora_adapter
```

### 2. Reproduce the experiment

1. **Local preparation and baseline.** Open notebooks 01 and 02 with the project kernel and `notebooks/` as the working directory. Run 01 first. The baseline supports MPS, CUDA and CPU.
2. **Training and evaluation.** Open [notebook 03 in Colab](https://colab.research.google.com/github/tushar7058/DocGlassesAssignment/blob/main/notebooks/03_qlora_finetuning.ipynb) with a GPU runtime. It clones the repository, prepares missing splits and uses the committed baseline for paired comparisons. To compare with your own baseline, copy your local `results/evaluation_results.json` into the cloned `results/` directory before evaluation.
3. **Save your run.** Section 8 evaluates the reloaded adapter. Section 9 downloads the adapter ZIP and both result files. Extract the ZIP into `artifacts/qlora_adapter/` before local export.

To evaluate a downloaded adapter instead, run 01 and follow the prerequisites in 04. The repository already includes baseline predictions.

### 3. GGUF Conversion & Local Serving (`127.0.0.1`)

Run from the project root. With the GGUF and local build already present, start the CPU server in one terminal.

```bash
artifacts/tools/llama.cpp/build/bin/llama-server \
  -m artifacts/gguf/clinical-notes-Q4_K_M.gguf \
  --load-mode none --alias clinical-notes --host 127.0.0.1 --port 8080 -c 4096 -np 1
```

In a second terminal, send a synthetic dialogue. Stop the server with Ctrl+C in the first terminal.

```bash
.venv/bin/python main.py --dialogue "Doctor: What brings you in? Patient: Headache for three days."
```

To rebuild from the adapter, use a Python environment with Torch, Transformers, PEFT, Accelerate and the llama.cpp conversion dependencies. Build the llama.cpp targets `llama-quantize` and `llama-server` first. The local build used commit `ca717f3` with Metal disabled. The merge reads the base revision from training telemetry.

```bash
source .venv/bin/activate
# For a fresh checkout with CMake and a C++ compiler installed
mkdir -p artifacts/tools
git clone https://github.com/ggml-org/llama.cpp.git artifacts/tools/llama.cpp
git -C artifacts/tools/llama.cpp checkout ca717f3052fc52acb9c0849df901ced6dab34150
cmake -S artifacts/tools/llama.cpp -B artifacts/tools/llama.cpp/build -DGGML_METAL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build artifacts/tools/llama.cpp/build --target llama-quantize llama-server -j 4
uv pip install peft==0.22.0 accelerate==1.16.0 sentencepiece protobuf gguf==0.19.0 xxhash
# Place the adapter files directly under artifacts/qlora_adapter/
python deployment/merge_adapter.py
LLAMA_CPP_DIR=artifacts/tools/llama.cpp ./deployment/convert_to_gguf.sh \
  artifacts/merged_model artifacts/gguf/clinical-notes
```

## Verified Dataset Profile (`MTS-Dialog`)

| Item | Observed value |
|---|---|
| Source & commit | `https://github.com/abachaa/MTS-Dialog` (`3ff0801933608d6f570468c13125125fb5cabdea`) |
| Licence | CC BY 4.0 |
| Raw rows | 1,501 (1,201 train / 100 val / 200 test-1) |
| Final disjoint encounters | 1,496 (1,196 train / 100 validation / 200 test) |
| Deduplication | 2 intra-train rows merged; 3 cross-split duplicates removed from train |

The data comes from [Ben Abacha, Yim, Fan and Lin (EACL 2023)](https://aclanthology.org/2023.eacl-main.168) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We grouped sections, removed duplicate encounters and mapped the notes to five fields. The [split manifest](results/split_manifest.json) contains encounter IDs. Patient-level identifiers were unavailable for an independent patient-level overlap check.

## Training settings

Unsloth trained a 4-bit QLoRA adapter on `Qwen/Qwen2.5-1.5B-Instruct` over two epochs on a Tesla T4. Rank and alpha were both 16, with zero dropout. The run used a learning rate of 0.0002, cosine decay, 10 warmup steps, paged 8-bit AdamW, weight decay 0.01 and seed 42. A batch of two with four accumulation steps gave an effective batch of eight. The sequence limit was 2,048 tokens. Training took 486.8 seconds with a peak training VRAM allocation of 7,407.68 MiB (7,786 MiB reserved).

## Results

The [evaluation results](results/evaluation_results.json) cover the same held-out encounters before GGUF conversion. See the [paired error review](results/hallucination_analysis.md) for unsupported claims and omissions.

| Metric | Base model | Fine-tuned model |
|---|---:|---:|
| Test examples | 200 | 200 |
| Valid JSON with all five fields | 109/200 (54.5%) | 197/200 (98.5%) |
| Mean ROUGE-L (`rouge-score==0.1.2`) | 0.245028 | 0.680491 |
| Peak evaluation VRAM | Unrecorded on MPS | 6,382.21 MiB |

### Error analysis

Fine-tuning reduced invalid notes from 91 to 3. All three remaining failures ended inside a history string. Valid notes still contained errors. In the [paired review](results/hallucination_analysis.md), the base model invented follow-up instructions and a diagnosis. The adapter added unsupported demographic details, changed symptom timing and placed a completed vaccination in the plan. It also described medication use in history while marking medications unmentioned.

The missing-information phrase accounted for 80.1% of fields in valid fine-tuned notes. Repeated wording can raise ROUGE-L even when important details are missing. A reviewer should check timing, medications and proposed actions against the dialogue.

#### Five invented facts in fine-tuned predictions

Each quotation comes from a saved test prediction. The encounter IDs link the examples to the [raw outputs](results/evaluation_results.json). These cases were selected to illustrate errors, so they cannot establish how often hallucinations occur.

| Encounter | Model wording | What the dialogue supports |
|---|---|---|
| `enc_bf973e4af533` | “Prevacid 20 mg q.d.” | The patient stopped Prevacid because of diarrhea. Neither dose nor frequency was given. |
| `enc_82d2caafe184` | “Ativan IV sedation because she was very agitated” | The speakers confirm sedation with Ativan. They give no route and never describe agitation. |
| `enc_94a7b645e1ee` | “bilateral hip pain for approximately two years” | Only the right hip had hurt for two years. Left hip pain began recently. |
| `enc_eadf2df0c246` | “a 52-year-old Hispanic female who lives at home” | The family member discusses medicine bottles. Age, ethnicity and living arrangements are unspecified. |
| `enc_3eb77c57c3b7` | “He denies any significant cardiac symptoms.” | The patient says a follow-up went well. No one asks about current symptoms or records a denial. |

### Local GGUF comparison

The merged F16 (2.9 GiB) and Q4_K_M (940 MiB) models each returned three valid five-field notes through `LocalLLMClient` on loopback. Both used the same prompts, temperature 0 and a 512-token limit. With default memory mapping the first F16 request timed out after 120 seconds. Both runs completed with `--load-mode none`.

| Test encounter | F16 | Q4_K_M |
|---|---|---|
| `enc_97c6b13cf17a` | “Discharged.” in assessment | “Discharge.” in assessment |
| `enc_bdeca2218068` | Lists both supplements in medications but adds unsupported “Unremarkable.” history | Lists supplements in history and marks medications unmentioned |
| `enc_499b95179736` | Incorrectly calls both vaccination statuses unknown | “Flu and pneumonias.” loses both vaccination statuses |

The small comparison confirms that local inference works. It cannot establish equivalent quality. Review generated fields against the source dialogue before use.

### Measured local example

On 21 December 2026 the Q4_K_M server answered test encounter `enc_97c6b13cf17a` at `http://127.0.0.1:18081/v1/chat/completions`. The startup example above uses port 8080. The client sends the dialogue with the shared system prompt.

```text
Doctor: So, Doctor Pai how is your patient that you told me about?
Guest_clinician: Oh, we discharged her, she went home.
Doctor: That's great!
Guest_clinician: Yeah.
```

The returned note passed schema validation but omitted the home destination.

```json
{
  "chief_complaint": "Not mentioned in the conversation.",
  "history": "Not mentioned in the conversation.",
  "medications": "Not mentioned in the conversation.",
  "assessment": "Discharge.",
  "plan": "Not mentioned in the conversation."
}
```

## What I would change with a week and a larger GPU

I would review a sample of training pairs to flag reference details that the dialogue never mentions, especially doses and patient demographics. I would then train a 7B model on the corrected data and compare it with the 1.5B model trained on the same examples. I would use the validation set to tune the generation limit and test whether constrained JSON decoding prevents incomplete notes. On a fresh held-out sample, I would compare unsupported claims, omissions and local inference latency alongside JSON validity and ROUGE-L.

## Reproducibility and assistance

The [experiment log](results/experiment_log.md) records the hyperparameters, environment, scoring method and timing gaps. The three measured compute phases took 42 min 43 s combined. **Estimated total project time was approximately 3 hours.**

I used Antigravity for development. Additional AI assistance supported Colab troubleshooting, code changes, evaluation checks, error analysis, export, testing and documentation. References included the assignment instructions, the MTS-Dialog README and paper, and the llama.cpp conversion scripts and CLI help. Model files are excluded from Git.

## Safety and Intended Use

Educational prototype only; not a medical device and not suitable for clinical diagnosis or autonomous documentation. Uses public `MTS-Dialog` data only (CC BY 4.0).
