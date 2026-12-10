# ArtEmotion-28 ST1

AIMS Advanced Language and Multimodal Models course project by Brummel Duasenge Mayano. Given a caption about a painting, we predict one of eight emotions and test whether seeing the painting helps. The lightweight system covers 28 languages. The matched AfroXLMR experiments focus on Swahili and Hausa. [Task and dataset](https://github.com/artemotion-28/artemotion-28#st1-cross-cultural-emotion-prediction)

Start with [Notebook 02](notebooks/02_Evaluation_and_Error_Analysis.ipynb) to explore the included results or read the [short system paper draft](docs/SYSTEM_PAPER_DRAFT.md) for the full protocol.

## Development results

| Scope and system | Text Macro-F1 | Text + image Macro-F1 | Local validation decoy checks passed |
| --- | ---: | ---: | ---: |
| CPU reference · 28 languages | 0.5319 | 0.5365 | 5/5 |
| GPU focus pilot · Swahili and Hausa | 0.5550 | 0.5720 | 1/5 |
| Contrastive GPU follow-up · same focus captions | 0.5550 | 0.5676 | 0/5 |

The GPU pilot's fusion gain was 1.69 Macro-F1 points on 735 captions from 80 paintings (95% paired artwork-cluster interval −1.52 to +5.32 points). The follow-up scored 0.5685 with a neutral image vector, nearly the same as with real artwork. The local checks use five constructed image swaps. The organizer runs a separate audit on hidden pairs. [System paper draft](docs/SYSTEM_PAPER_DRAFT.md) · [CPU results](results/development/) · [GPU audits](results/colab/)

### Matched Swahili and Hausa experiments

| System | Dev Macro-F1 | Test Macro-F1 |
| --- | ---: | ---: |
| TF-IDF + LinearSVC | 0.5103 | 0.5244 |
| TF-IDF + LinearSVC with CLIP + Ridge | 0.5181 | 0.5182 |
| AfroXLMR text | 0.5342 | 0.5550 |
| AfroXLMR with caption-conditioned CLIP fusion | 0.5502 | 0.5720 |

All four systems use the same 11,157 training captions, 2,760 validation captions for model selection, and 735 held-out captions from the dataset's `val` partition for the course test. Splits are disjoint by painting. The follow-up reuses the same test paintings and should be read as exploratory. [Matched split and baseline configuration](results/colab/matched_cpu/matched_summary.json) · [AfroXLMR configuration](results/colab/focus-afro-20261208-183024/run_summary.json)

![Macro-F1 by language on the same held-out captions](results/colab/audit/figures/focus_macro_f1.png)

### AfroXLMR + CLIP results by language

| Held-out language | Captions | Text-only Macro-F1 | Multimodal Macro-F1 | Change |
| --- | ---: | ---: | ---: | ---: |
| Swahili | 372 | 60.60% | **63.84%** | +3.24 pp |
| Hausa | 363 | 50.41% | **50.55%** | +0.15 pp |
| Two-language macro-average | 735 | 55.50% | **57.20%** | +1.69 pp |

These course results come from the original AfroXLMR pilot on 80 held-out paintings. The 95% paired painting-cluster interval for the two-language gain was −1.52 to +5.32 percentage points. The pilot passed one of five local artwork-swap checks. Codabench reports a per-language breakdown for complete submissions, which require text-only and multimodal labels for every input ID. [Audited metrics](results/colab/audit/metrics.csv) · [Task submission format](https://github.com/artemotion-28/artemotion-28#submission-format)

## Notebooks and documents

| Open | What it covers |
| --- | --- |
| [01 · Data and experiments](notebooks/01_Data_and_Experiments.ipynb) | Data audit, CPU training, cached CLIP features and development ZIP generation |
| [02 · Evaluation and error analysis](notebooks/02_Evaluation_and_Error_Analysis.ipynb) | Per-language metrics, uncertainty, artwork swaps and examples |
| [03 · GPU model upgrade](notebooks/03_GPU_Model_Upgrade.ipynb) | AfroXLMR or XLM-R fine-tuning and caption-conditioned fusion |
| [04 · Decoy-aware GPU follow-up](notebooks/04_GPU_Decoy_Aware_Followup.ipynb) | Contrastive fusion, real/neutral/wrong artwork controls and checkpoint reuse |
| [Research log](docs/RESEARCH_LOG.md) · [Model audit](docs/MODEL_AUDIT.md) · [Project plan](docs/PROJECT_PLAN.md) | Experiment decisions, matched comparisons and evaluation protocol |

The repository contains experiment code, notebooks, aggregate result tables and figures. The scripts download the pinned dataset and model files or use an existing local copy. [Dataset and license](https://github.com/artemotion-28/artemotion-28#license)

## Reproduce on CPU

Run from the repository root with Python 3.12. The first feature extraction downloads the pinned CLIP ONNX model and builds a reusable image cache. [Reference environment](results/development/reproducibility.json)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/artemotion-28/artemotion-28.git artemotion_dataset
git -C artemotion_dataset checkout 290e1979614985eb0338084616b00beabce637e7
python src/vision.py artemotion_dataset cache/clip_int8.npz vision_model_int8.onnx
python src/experiment.py artemotion_dataset cache/clip_int8.npz results/development
PYTHONPATH=src python -c 'from pathlib import Path; from analysis import analyze; analyze(Path("artemotion_dataset"), Path("results/development"))'
```

For Jupyter, install it in the same environment with `python -m pip install notebook`. Notebook 02 runs directly with the tracked results. To reproduce the CPU predictions from Jupyter, open Notebook 01 and set `RETRAIN = True`. Its Colab setup expects a copy of the project under `My Drive/ArtEmotion-ST1`. Set `PROJECT_DIR` if using another path. Notebook 02 uses the generated predictions and the dataset images for its optional examples.

The CPU training command writes `results/development/st1_dev.zip`. The ZIP contains `predictions_text.csv` and `predictions_multimodal.csv`, with one row per official input ID in each file. [Codabench ST1](https://www.codabench.org/competitions/18466/)

## Run on Colab GPU

Open Notebook 03 or 04 in Colab, select **Runtime → Change runtime type → GPU**, and run all cells. The default profile uses AfroXLMR on Swahili and Hausa. Both notebooks download pinned public inputs and can write logs and outputs to `My Drive/ArtEmotion-ST1-GPU-Runs/<run-id>/`. For another experiment with the same text configuration, use Notebook 04's `REUSE_TEXT_RUN` with the Drive folder containing a saved checkpoint and its manifest.

`run_status.json` records the latest stage. The latest `text_learning_curve.csv` shows progress during text training. Once the run completes, the results ZIP contains the tables needed for analysis. `src/audit_colab.py` checks saved predictions against the pinned annotations, `src/matched_cpu.py` trains the matched sparse reference, and `src/plot_colab_audit.py` regenerates the audit plots.

## Official evaluation

The full-coverage CPU system is the development submission candidate. Official evaluation requires the organizers' test release. Use a separate evaluation checkout, record its release commit and run the frozen CPU configuration.

```bash
python src/vision.py artemotion_evaluation cache/clip_int8.npz vision_model_int8.onnx
python src/experiment.py artemotion_evaluation cache/clip_int8.npz results/evaluation \
  --phase test --selection results/development/development_summary.json
```

The export checks the cached encoder revision and compares labeled training artwork names and paths with the organizer's evaluation artwork manifest. It refits on the permitted `train` and `val` annotations and writes `results/evaluation/st1_test.zip`. [Official timeline](https://github.com/artemotion-28/artemotion-28#important-dates)

## Course and research resources

The experiment uses the course's TF-IDF, fine-tuning, CLIP and multimodal evaluation concepts. The project plan and paper document how those ideas were applied. [AIMS labs](https://github.com/shmuhammadd/aims-nlp-course/tree/main/AIMS2026/practical) · [Course tutorials](https://sites.google.com/aims.ac.za/advanced-language/tutorials) · [ArtELingo-28 paper](https://aclanthology.org/2024.emnlp-main.1165/) · [SemEval system-paper guide](https://semeval.github.io/system-paper-template.html)
