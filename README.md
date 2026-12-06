# OCR-free Document Extraction with Targeted Cross-Modal Adaptation

Parameter-efficient fine-tuning of an OCR-free vision-language model for key information extraction from **degraded** document images (blurred, crumpled, badly lit scans and photos).

The model reads the image directly and returns JSON. There is no separate OCR stage whose errors would propagate into the result. The method adapts **less than 1 % of the parameters** of Qwen2-VL-2B-Instruct and trains on a single 12 GB consumer GPU.

```mermaid
flowchart LR
    A[Document image] --> B[Vision encoder<br/>frozen]
    B --> C[Modal projector<br/>visual.merger + LoRA]
    C --> D[Language decoder<br/>attention + MLP with LoRA]
    D --> E[JSON: company, date,<br/>address, total]
```

## Highlights

- **Targeted cross-modal adaptation.** Standard LoRA adapts only the attention layers of the language decoder. Here LoRA adapters are also placed on:
  - the **modal projector** (`visual.merger`), which connects vision and language;
  - the **decoder MLP layers**.

  This trains 0.84 % of the parameters, versus 0.197 % for standard LoRA.
- **+0.072 macro Entity F1 over standard LoRA** (0.4116 vs 0.3396) on a 2082-image robustness benchmark. The gain is statistically significant (paired Wilcoxon test, p < 0.001).
- **Robustness benchmark.** 347 SROIE receipts × 6 degradation levels (L0–L5). Levels L4 and L5 are never seen in training.
- **Adaptive preprocessing.** It addresses a failure mode we found in the base model: on clean scans it answers without reading the image in 32 % of cases.
- **Runs on a 12 GB GPU.** The base model is quantised to 4 bit (QLoRA, NF4). One configuration trains in 70–80 min on an RTX 4070 Ti and peaks at about 4.6 GB of memory.

## Results

Macro Entity F1 (exact field match), averaged over the six degradation levels of `results/benchmark_2082`:

| Configuration | Trainable parameters | Macro Entity F1 |
|---|---|---|
| **Targeted cross-modal adaptation + geometry loss (proposed)** | 0.84 % | **0.4116** |
| Targeted cross-modal adaptation (ablation A) | 0.84 % | 0.4078 |
| Standard LoRA, decoder attention only | 0.197 % | 0.3396 |
| Standard LoRA + geometry loss (ablation B) | 0.197 % | 0.3373 |
| Qwen2-VL-2B, no fine-tuning | 0 | 0.2156 |
| EasyOCR cascade | – | 0.0958 |
| Donut fine-tuned on SROIE (reference) | all | 0.4268 |

Per-level Entity F1:

| Configuration | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| Proposed method | 0.550 | **0.622** | 0.239 | **0.539** | 0.419 | 0.101 |
| Standard LoRA | 0.490 | 0.538 | 0.148 | 0.460 | 0.343 | 0.058 |
| Donut | 0.620 | 0.567 | 0.266 | 0.499 | 0.485 | 0.124 |

What the experiments show:

- **The proposed method beats standard LoRA at every level.** On L1 and L3 it also beats Donut.
- **The gain is significant.** On the degraded levels L1–L3, ANLS is 0.7046 vs 0.6653 (paired Wilcoxon test, p ≈ 1.1e-13).
- **The gain comes from the cross-modal adapters.** Ablations attribute it to the targeted adaptation.
- **It does not depend on quantisation.** The advantage holds without 4-bit quantisation (bf16).

Where the numbers live:

- full reports with per-sample predictions: `results/final_benchmark_full2082.json`;
- statistical tests: `results/hypothesis_full2082*.json`;
- figures: `results/plots_full2082/`.

## Repository layout

```
.
├── src/
│   ├── data/            SROIE / FUNSD / WildReceipt parsers, dataset, company-grouped split,
│   │                    benchmark generator
│   ├── augmentations/   controlled degradations L0–L5 and adaptive preprocessing
│   ├── models/          LoRA placement, the three training scripts, loss schedule,
│   │                    checkpoint selection
│   ├── losses/          geometry loss (GIoU + Smooth L1)
│   └── evaluation/      metrics (Entity F1, ANLS, tree edit distance), evaluator,
│                        baselines (EasyOCR cascade, Donut, Qwen2-VL), statistical tests
├── runners/             standalone experiment and diagnostic scripts
├── notebooks/           00 data and degradations, 01 training and evaluation,
│                        02 full benchmark (loads the saved reports)
├── configs/base_training.yaml   hyperparameters, checked against the code by a test
├── tests/               pytest suite and a mutation check for the tests themselves
├── data/cache_sroie/    SROIE train (626 documents) and test (347 documents)
├── results/             reports, statistics, figures and the frozen benchmark
│   └── benchmark_2082/  2082 images + metadata.json
├── requirements.txt
└── Dockerfile           CUDA 12.1 + Python 3.10
```

Key modules:

| File | Purpose |
|---|---|
| `src/models/adapters.py` | LoRA placement: standard and targeted cross-modal |
| `src/models/train_baseline_lora.py` | standard LoRA training |
| `src/models/train_targeted_lora.py` | targeted cross-modal adaptation |
| `src/models/train_full_method.py` | full method: adaptation + geometry loss |
| `src/models/spatial_readout.py` | feature readout for the geometry loss, including from the projector output |
| `src/models/checkpoint_selection.py` | checkpoint selection on the validation split |
| `src/losses/geometry_loss.py` | geometry loss and its per-epoch weight |
| `src/augmentations/degradations.py` | degradation levels L0–L5 and adaptive preprocessing |
| `src/data/split_utils.py` | split with no shared companies, balanced document weights |
| `src/evaluation/metrics.py` | Entity F1, ANLS, JSON tree edit distance |
| `src/evaluation/statistical_testing.py` | Wilcoxon test, Bonferroni correction, bootstrap |

## Installation

You need Python 3.10 and an NVIDIA GPU with CUDA and at least 12 GB of memory for training and inference. The tests run on CPU.

```bash
git clone https://github.com/YaroslavFetisov/ocr-free-experiments.git
cd ocr-free-experiments

conda create -n ocr_free_vlm python=3.10
conda activate ocr_free_vlm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Or use Docker:

```bash
docker build -t ocr-free-vlm .
docker run --gpus all -it ocr-free-vlm
```

Model weights (Qwen2-VL-2B-Instruct, Donut, EasyOCR) are downloaded from the Hugging Face Hub on first use.

## Tests

```bash
python -m pytest -q tests
```

The suite covers:

- metrics;
- data splitting;
- degradations;
- adapter placement and the trainable-parameter audit;
- the loss schedule;
- checkpoint selection;
- resumable runs;
- that `configs/base_training.yaml` matches the code;
- that no evaluation path uses mock outputs or hard-coded metrics.

`tests/mutation_check.py` deliberately breaks each contract and requires the guarding test to fail, so the tests themselves are tested.

## Reproducing the experiments

All reports are already in `results/`, so you can inspect the results without recomputing anything. `notebooks/02_stage5_full_gpu_benchmark.ipynb` loads the saved reports and computes only what is missing.

**1. Benchmark.** It is already generated and frozen in `results/benchmark_2082/`. To regenerate it with `src/data/generate_benchmark.py` (seed 42):

```bash
python -m src.data.generate_benchmark --output_dir results/benchmark_2082
```

**2. Training.** Each command trains one configuration and saves checkpoints to `results/checkpoints/`. Defaults: 6 epochs, lr 1e-4, effective batch size 4.

```bash
python src/models/train_baseline_lora.py                  # standard LoRA
python src/models/train_targeted_lora.py                  # targeted cross-modal adaptation
python src/models/train_full_method.py                    # proposed method
python src/models/train_full_method.py --standard_lora    # ablation B
```

**3. Evaluation and statistics.** Covers all 2082 images and takes about 2 h per Qwen2-VL model. An interrupted run resumes where it stopped.

```bash
export LIMIT_PER_LEVEL=347
export PARTIAL_DIR=results/full2082_partial
export OUT_PATH=results/final_benchmark_full2082.json
export BENCH=results/final_benchmark_full2082.json
export OUT_STATS=results/hypothesis_full2082.json
python runners/run_prefiltered_benchmark.py
python runners/compare_all_models.py
python runners/make_publication_plots.py
```

Set `LOAD_IN_4BIT=0` to evaluate without quantisation. Use `MODELS_ONLY` to evaluate a subset of models.

**4. Diagnostics** (`runners/`):

| Script | Question |
|---|---|
| `run_zeroshot_baseline.py` | quality of Qwen2-VL without fine-tuning |
| `run_l1_ablation.py`, `run_l2_ablation.py`, `run_l4_ablation.py` | why particular degradation levels are unexpectedly easy or hard |
| `select_prefilter_on_val.py` | choosing the preprocessing parameters on the validation split |
| `diagnose_absolute_scores.py` | why absolute scores differ from those reported in the literature |
| `diagnose_geometry_head.py` | where the model keeps information about field positions |

## Data

- **SROIE** (ICDAR 2019 Robust Reading Challenge on Scanned Receipts OCR and Information Extraction), task 3. The four fields are `company`, `date`, `address` and `total`.
  - The copy used here is in `data/cache_sroie/`.
  - The degraded benchmark is in `results/benchmark_2082/`.
  - The data belong to the SROIE authors and are used here for research purposes only.
- **Trained adapter weights** (`results/checkpoints/`) are not included because of their size. The training commands above reproduce them.
