# COPD & Abnormal Lung-Sound Detection for Edge AI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](docs/hashmi_hinojosa_sung_2026_edge_lung_sound_compression.pdf)
[![Python 3.10 / 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB.svg)](environment.yml)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg)](https://pytorch.org/)
[![Deployment: ONNX & TFLite Micro](https://img.shields.io/badge/Edge-ONNX%20INT8%20%7C%20TFLite%20Micro-009688.svg)](docs/DEPLOY.md)

An end-to-end research and deployment pipeline for **abnormal respiratory sound detection** on resource-constrained microcontrollers (**STM32N6** with Neural-ART NPU and **Raspberry Pi Pico 2**). The repository spans multi-dataset respiratory audio preprocessing, baseline and self-supervised audio transformer training, cross-architecture knowledge distillation, structured/unstructured pruning, quantization-aware training, RepQ-ViT transformer quantization, and microcontroller artifact generation.

> **Paper:** *Modern Quantization Algorithms and Knowledge Distillation Techniques Improve Compression on Lung Disease Detection Models* — Zak Hashmi, Jonathan Hinojosa, Eugenia Sung (Rice University, ELEC 482) · [**Read the PDF**](docs/hashmi_hinojosa_sung_2026_edge_lung_sound_compression.pdf)  
> **Task Definition:** Models classify 5-second bandpass-filtered respiratory audio windows (2.5 s overlap) into **normal (`0`)** vs. **abnormal lung sounds (`1` — crackles, wheezes, or other adventitious sounds)**. Labels indicate abnormal sound presence rather than a direct clinical COPD diagnosis.

---

## Table of Contents

- [Key Findings](#key-findings)
- [Datasets & Preprocessing](#datasets--preprocessing)
- [Model Zoo](#model-zoo)
- [Benchmark Results](#benchmark-results)
  - [1. Baseline, Pretrained, and Distilled Models (FP32)](#1-baseline-pretrained-and-distilled-models-fp32)
  - [2. Cross-Dataset Generalization (Leave-One-Dataset-Out)](#2-cross-dataset-generalization-leave-one-dataset-out)
  - [3. Edge Compression: Sequential vs. Joint Methods](#3-edge-compression-sequential-vs-joint-methods)
  - [4. Audio Spectrogram Transformer Quantization (RepQ-ViT)](#4-audio-spectrogram-transformer-quantization-repq-vit)
- [Hardware Deployment Targets](#hardware-deployment-targets)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
  - [Environments](#environments)
  - [1. Data Download & Preprocessing](#1-data-download--preprocessing)
  - [2. Training & Knowledge Distillation](#2-training--knowledge-distillation)
  - [3. Compression & Microcontroller Export](#3-compression--microcontroller-export)
  - [4. Analysis & Robustness Tables](#4-analysis--robustness-tables)
- [Documentation](#documentation)
- [Citation](#citation)
- [License & Acknowledgements](#license--acknowledgements)

---

## Key Findings

1. **Multi-dataset scaling & knowledge distillation boost compact CNNs:** Training on the combined 3-dataset corpus (502 patients, 14,835 chunks) instead of ICBHI alone lifts ResNet18 test macro-F1 from **0.646** to **0.725** (and **0.737 ± 0.010** across 5 seeds). Distilling from a fine-tuned pretrained Audio Spectrogram Transformer (`ast_pretrained_combined`, **0.761** macro-F1) improves ResNet18 further to **0.747 ± 0.018** across 5 seeds (best seed: **0.764**, matching the 85.4M-parameter teacher at ~1/8th the parameters).
2. **Sequential structured pruning + INT8 PTQ vs. joint compression:**
   - **STM32N6 compiler results (ST Edge AI Core 4.1 on distilled ResNet18):** Every deployable INT8 model maps 100% of execution epochs to the Neural-ART NPU. **GETA-INT8** retains the highest accuracy at small storage (**0.735** macro-F1 at **1.97 MiB** flash, 5.4× smaller than INT8 PTQ), whereas **structured pruning** is the only method that shrinks flash, peak RAM, and MACs together (**Prune 70%**: **0.95 MiB** flash, **100 KiB** RAM, **66 M MACs** — 11.2×, 4.8×, and 10.7× reductions vs. INT8 PTQ at **0.678** macro-F1; **Prune 30%**: **0.742** macro-F1 at **5.20 MiB** / **327 KiB** / **346 M MACs**).
   - **Distillation improves compression robustness:** Under compression, the AST-distilled ResNet18 outperforms the plain ResNet18 in 6 of 9 compressed configurations, with statistically significant gains under **30% pruning (`+0.040`)** and **GETA-mixed (`+0.049`)**.
   - **On LEAN (ICBHI):** 70% structured pruning + INT8 reaches **42.5 KB ONNX** (14× smaller) and **6.9 M FLOPs** (7.3× fewer) — and **30 KB** as a full-INT8 `.tflite` for Pico 2 — without measurable accuracy loss.
3. **Theory vs. deployment gap in joint compression:**
   - **Hybrid (unstructured pruning + QAT)** reaches 60% global sparsity with strong accuracy (**0.728** combined distilled / **0.646** ICBHI ResNet18), but standard dense NPU/MCU kernels store and multiply every zero, yielding the exact same flash (`10.64 MiB`), RAM (`476 KiB`), and MACs (`709 M`) as plain INT8 PTQ.
   - **GETA** targets parameter-heavy late layers (`fc1` on LEAN, `layer4` on ResNet18) rather than FLOP/activation-heavy early layers, leaving peak RAM unchanged (`476 KiB` on ResNet18); its `construct_subnet()` export also fails without manual channel slicing, and **GETA-mixed** relies on learned non-linear power activations ($|x|^t$) that lose accuracy when exported to standard INT8 kernels (**0.722 → 0.694** on combined distilled; **0.650 → 0.473** on ICBHI ResNet18).
4. **RepQ-ViT scales AST down to W6A6:** Scale-reparameterized PTQ preserves `ast_pretrained_combined` (**0.761** FP32 → **0.758** W8A8, **0.754** W6A6) and `ssast_small_combined` (**0.710** FP32 → **0.715** W8A8, **0.704** W6A6), before collapsing at W4A4.
5. **Cross-dataset domain shift remains severe:** Under Leave-One-Dataset-Out (LODO) evaluation, all models drop substantially when tested on an unseen clinical corpus (e.g., macro-F1 drops to **0.352–0.412** when holding out SPRSound), underscoring microphone and label-granularity differences across cohorts.

---

## Datasets & Preprocessing

All datasets are resampled to **16 kHz mono**, filtered with a **50–2000 Hz 5th-order Butterworth bandpass filter**, and segmented into **5.0 s windows** with **2.5 s overlap** (80,000 samples per chunk). For 2D models, each chunk is converted to a **128-bin log-mel spectrogram** (`fmax=2000`, shape `[128, 157]`) normalized to `[0, 1]` via `clip((dB + 80) / 80, 0, 1)`.

All train/validation/test splits are strictly **patient-grouped** (`GroupShuffleSplit` on `dataset_name + patient_id`) so recordings from the same patient never cross split boundaries.

| Dataset | Source | Label Granularity | Total Corpus Role |
|---|---|---|---|
| **ICBHI 2017** | Kaggle (`vbookshelf/respiratory-sound-database`) | Cycle-level crackle / wheeze timestamps | Standalone (`icbhi`: 4,882 train / 871 test chunks; 88 / 19 test patients) & part of `combined` |
| **KAUH** | Kaggle (`arashnic/lung-dataset`) | Recording-level (`W`, `C`, `N`) inherited by chunks | Part of `combined` (1,506 chunks, 88 patients in LODO) |
| **SPRSound 2022** | GitHub (`SJTU-YONGFU-RESEARCH-GRP/SPRSound`) | Event-level JSON timestamps (normal vs. wheeze/crackle/rhonchi/stridor) | Part of `combined` (6,424 chunks, 288 patients in LODO) |
| **Combined** | ICBHI + KAUH + SPRSound | Unified binary abnormal-sound label | **502 patients, 14,835 chunks** (seed-42 split: 10,025 train / 2,623 test across 351 / 76 patients) |

---

## Model Zoo

Implemented in [`src/models/`](src/models/):

| Model Key | Architecture | Input Modality | Pretrained Initialization | Params | Source |
|---|---|---|---|---|---|
| `lean` | Custom CNN + 1D AvgPool + BiLSTM (hidden=32) | 1D Waveform `[80000]` + 2D Mel `[128, 157]` | From scratch | 148,770 | [`lean.py`](src/models/lean.py) |
| `efficientat` | MobileNetV3-Small (1-ch adapted) | 2D Mel `[1, 128, 157]` | From scratch | 1,519,618 | [`efficientat.py`](src/models/efficientat.py) |
| `resnet` | ResNet18 (1-ch mean-collapsed `conv1`) | 2D Mel `[1, 128, 157]` | ImageNet (`ResNet18_Weights.DEFAULT`) | 11,171,266 | [`resnet.py`](src/models/resnet.py) |
| `ast` | Audio Spectrogram Transformer | 2D Mel `[157, 128]` | From scratch | 85,397,762 | [`ast.py`](src/models/ast.py) |
| `ast_pretrained` | Audio Spectrogram Transformer | 2D Mel `[157, 128]` | `MIT/ast-finetuned-audioset-10-10-0.4593` | 85,397,762 | [`ast_pretrained.py`](src/models/ast_pretrained.py) |
| `ssast_tiny` | Self-Supervised AST (Tiny, 16×16 patch) | 2D Mel `[157, 128]` | `Simon-Kotchou/ssast-tiny-patch-audioset-16-16` | ~5.4 M | [`ssast.py`](src/models/ssast.py) |
| `ssast_small` | Self-Supervised AST (Small, 16×16 patch) | 2D Mel `[157, 128]` | `Simon-Kotchou/ssast-small-patch-audioset-16-16` | ~21.4 M | [`ssast.py`](src/models/ssast.py) |
| `ssast_base` | Self-Supervised AST (Base, 16×16 patch) | 2D Mel `[157, 128]` | `Simon-Kotchou/ssast-base-patch-audioset-16-16` | ~85.4 M | [`ssast.py`](src/models/ssast.py) |

---

## Benchmark Results

Full machine-generated tables with per-dataset breakdowns, confusion matrices, and paired patient-clustered bootstrap confidence intervals (2,000 resamples) are available in [`docs/FULL_RESULTS.md`](docs/FULL_RESULTS.md).

### 1. Baseline, Pretrained, and Distilled Models (FP32)

#### ICBHI-only (`4,882` train / `871` test chunks, `19` test patients)

| Run | Model | Macro-F1 | Accuracy | AUROC | Sensitivity | Specificity | Checkpoint Size |
|---|---|---|---|---|---|---|---|
| `resnet_icbhi` | ResNet18 | **0.646** | **0.662** | **0.680** | 0.791 | 0.503 | 44.76 MB |
| `lean_icbhi` | LEAN | 0.539 | 0.579 | 0.607 | 0.787 | 0.320 | 0.60 MB |
| `efficientat_icbhi` | MobileNetV3-S | 0.501 | 0.504 | 0.532 | 0.530 | 0.472 | 6.21 MB |
| `ast_icbhi` | AST (scratch) | 0.493 | 0.498 | 0.547 | 0.354 | 0.678 | 341.7 MB |

#### Combined Corpus (`10,025` train / `2,623` test chunks, `76` test patients, seed 42 split)

| Run | Model | Macro-F1 | Accuracy | AUROC | Sensitivity | Specificity | Checkpoint Size |
|---|---|---|---|---|---|---|---|
| `ast_pretrained_combined` | AST (AudioSet teacher) | **0.761** | **0.761** | **0.831** | 0.791 | 0.731 | 341.7 MB |
| `resnet_distilled_combined` | ResNet18 (distilled from AST) | **0.746** | **0.746** | **0.812** | 0.761 | 0.731 | 44.76 MB |
| `resnet_combined` | ResNet18 (plain) | 0.725 | 0.726 | 0.801 | 0.718 | 0.733 | 44.76 MB |
| `ssast_small_combined` | SSAST-Small | 0.710 | 0.711 | 0.787 | 0.768 | 0.656 | 85.78 MB |
| `ssast_tiny_combined` | SSAST-Tiny | 0.680 | 0.684 | 0.777 | 0.582 | 0.782 | 21.70 MB |
| `lean_combined` | LEAN | 0.653 | 0.653 | 0.648 | 0.650 | 0.656 | 0.60 MB |
| `efficientat_combined` | MobileNetV3-S | 0.651 | 0.652 | 0.683 | 0.716 | 0.590 | 6.21 MB |
| `ssast_base_combined` | SSAST-Base | 0.649 | 0.651 | 0.749 | 0.599 | 0.701 | 341.3 MB |
| `ast_combined` | AST (scratch) | 0.641 | 0.641 | 0.679 | 0.664 | 0.618 | 341.7 MB |

**5-Seed Robustness (Seeds `42, 0, 1, 2, 3` on identical patient split):**
- **Plain ResNet18:** `0.737 ± 0.010` macro-F1, `0.808 ± 0.012` AUROC
- **Distilled ResNet18:** `0.747 ± 0.018` macro-F1 (best seed `s0`: **0.764**), `0.818 ± 0.024` AUROC (paired difference vs. plain: `+0.010` macro-F1, 95% CI `−0.006 to +0.023`; on KAUH subset: `+0.057`, 95% CI `+0.004 to +0.105`)

---

### 2. Cross-Dataset Generalization (Leave-One-Dataset-Out)

Models trained on two datasets and evaluated on the entire held-out third dataset:

| Held-Out Dataset (Chunks / Patients) | AST Teacher Macro-F1 (AUROC) | Distilled ResNet18 Macro-F1 (AUROC) | Plain ResNet18 Macro-F1 (AUROC) |
|---|---|---|---|
| **ICBHI** (`6,905` / `126`) | 0.575 (0.648) | 0.461 (0.599) | 0.447 (0.592) |
| **KAUH** (`1,506` / `88`) | 0.674 (0.754) | 0.639 (0.697) | 0.584 (0.634) |
| **SPRSound** (`6,424` / `288`) | 0.383 (0.724) | 0.352 (0.548) | 0.412 (0.575) |

---

### 3. Edge Compression: Sequential vs. Joint Methods

#### Distilled ResNet18 (`resnet_distilled_combined`, 2,623 test chunks / 76 patients)

| Method | Macro-F1 (95% CI) | ONNX Size | FLOPs | BOPs | Flash Est. | Peak RAM Est. | STM32N6 | Pico 2 | Deployable |
|---|---|---|---|---|---|---|---|---|---|
| `fp32_baseline` | 0.746 (0.69–0.80) | 44.68 MB | 707.9 M | 707.9 M | 43,619 KB | 1,584 KB | yes | no | yes |
| `int8_ptq` | 0.744 (0.69–0.80) | 11.29 MB | 707.9 M | 44.24 M | 10,980 KB | 396 KB | yes | no | yes |
| `prune0_int8` (control) | 0.724 (0.67–0.78) | 11.29 MB | 707.9 M | 44.24 M | 10,980 KB | 396 KB | yes | no | yes |
| `prune30_int8` | **0.742** (0.69–0.79) | 5.55 MB | 345.1 M | 21.57 M | 5,379 KB | 272 KB | yes | no | yes |
| `prune50_int8` | 0.705 (0.64–0.77) | 2.88 MB | 180.9 M | 11.31 M | 2,766 KB | 198 KB | yes | yes | yes |
| `prune70_int8` | 0.678 (0.61–0.74) | **1.06 MB** | **65.9 M** | **4.12 M** | **994 KB** | **118 KB** | yes | yes | yes |
| `hybrid_prune_qat` (60% sparse) | 0.728 (0.68–0.77) | 11.29 MB | 707.9 M | 44.24 M | 10,980 KB | 396 KB | yes | no | yes |
| `geta_int8` | 0.735 (0.66–0.81) | 2.19 MB | 394.6 M | 24.66 M | 2,070 KB | 396 KB | yes | yes | yes |
| `geta_mixed` (4–8 bit sim) | 0.722 (0.67–0.77) | *0.99 MB (theo.)* | 397.0 M | 20.11 M | — | — | — | — | **no** |
| `geta_mixed_as_int8` | 0.694 (0.64–0.74) | 1.79 MB | 397.0 M | 24.81 M | 1,681 KB | 396 KB | yes | yes | yes |

#### ICBHI Compression Benchmarks: ResNet18 (`resnet_icbhi`) & LEAN (`lean_icbhi`)

| ResNet18 (`resnet_icbhi`) | Macro-F1 | Size | FLOPs | LEAN (`lean_icbhi`) | Macro-F1 | Size | FLOPs |
|---|---|---|---|---|---|---|---|
| FP32 Baseline | 0.645 | 42.6 MB | 707.9 M | FP32 Baseline | 0.539 | 590.5 KB | 50.4 M |
| INT8 PTQ | 0.642 | 10.8 MB | 707.9 M | INT8 PTQ | 0.553 | 198.8 KB | 50.4 M |
| Prune 50% → INT8 | 0.589 | 2.7 MB | 180.9 M | Prune 50% → INT8 | 0.568 | 69.9 KB | 14.9 M |
| **Prune 70% → INT8** | **0.611** | **1.0 MB** | **65.9 M** | **Prune 70% → INT8** | **0.571** | **42.5 KB** | **6.9 M** |
| Hybrid (Prune + QAT) | 0.646 | 10.8 MB | 707.9 M | Hybrid (Prune + QAT) | 0.565 | 198.8 KB | 50.4 M |
| GETA-INT8 | 0.562 | 1.9 MB | 380.1 M | GETA-INT8 | 0.593 | 122.3 KB | 50.3 M |
| GETA-mixed → INT8 | 0.473 | 1.8 MB | 400.6 M | Hybrid MoE (3 experts)* | 0.613 | 607.5 KB | 151.2 M |

<sub>*Hybrid MoE is not deployable as a single-budget edge model (3× flash and 3× compute). See [`docs/FINDINGS.md`](docs/FINDINGS.md) and [`docs/FINDINGS_resnet.md`](docs/FINDINGS_resnet.md) for full statistical comparisons.</sub>

<p align="center">
  <img src="results/compression_resnet/pareto.png" alt="ResNet18 Compression Pareto Frontier" width="49%"/>
  <img src="results/compression/pareto.png" alt="LEAN Compression Pareto Frontier" width="49%"/>
</p>

---

### 4. Audio Spectrogram Transformer Quantization (RepQ-ViT)

Scale-reparameterized Post-Training Quantization ([`src/compression/run_repq_ast.py`](src/compression/run_repq_ast.py)) on the combined test split (64 class-stratified calibration samples):

| Model | FP32 Macro-F1 (Size) | RepQ W8A8 (Theo. Size) | RepQ W6A6 (Theo. Size) | RepQ W4A4 (Theo. Size) |
|---|---|---|---|---|
| `ast_pretrained_combined` | 0.761 (341.7 MB) | **0.758** (86.19 MB) | **0.754** (64.91 MB) | 0.330 (43.63 MB) |
| `ssast_small_combined` | 0.710 (85.78 MB) | **0.715** (21.70 MB) | **0.704** (16.36 MB) | 0.552 (11.03 MB) |
| `ssast_tiny_combined` | 0.680 (21.70 MB) | 0.652 (5.54 MB) | **0.675** (4.20 MB) | 0.375 (2.86 MB) |

---

## Hardware Deployment Targets

> **Verification Status:** All `.onnx`, `.tflite`, and C-array (`.cc`/`.h`) artifacts were verified on host using ONNX Runtime and the TFLite reference interpreter, and the deployable INT8 **distilled ResNet18** models were compiled with **ST Edge AI Core 4.1** for the STM32N6 (results below, reported in [the paper](docs/hashmi_hinojosa_sung_2026_edge_lung_sound_compression.pdf)). Physical on-board inference latency, power/energy measurements, and Pico 2 TFLite Micro arena measurements remain future work (`measured_latency.csv` templates are ready for population).

### STM32N6 Compiler Cost (`ST Edge AI Core 4.1`, Distilled ResNet18)

All epochs of every deployable INT8 ResNet18 configuration mapped onto the **Neural-ART NPU** with zero CPU fallback:

| Model | Macro-F1 | MACs (M) | Flash (MiB) | RAM (KiB) | NPU Epochs |
|---|---|---|---|---|---|
| `INT8 PTQ` | 0.744 | 709 | 10.64 | 476 | 23 |
| `Hybrid` (60% unstructured) | 0.728 | 709 | 10.64 | 476 | 23 |
| `Prune 30%` | **0.742** | 346 | 5.20 | 327 | 21 |
| `GETA-INT8` | 0.735 | 396 | 1.97 | 476 | 29 |
| `Prune 50%` | 0.705 | 182 | 2.66 | 238 | 23 |
| `Prune 70%` | 0.678 | **66** | **0.95** | **100** | 20 |

### Target Board Overview

| Target Board | MCU / Accelerator | Memory | Runtime / Format | Key Notes | Guide |
|---|---|---|---|---|---|
| **STM32N6 (`NUCLEO-N657X0-Q`)** | Cortex-M55 @ 800 MHz + **Neural-ART NPU** | Ext. Octo-SPI Flash, 4.2 MB SRAM | ST Edge AI Core (`stedgeai`) / INT8 QDQ ONNX | All ResNet18 INT8 variants compile 100% to NPU epochs; LEAN's BiLSTM remains FP32 on CPU (with `_unidir.onnx` twins provided if BiLSTM import fails). | [`DEPLOY_resnet.md`](docs/DEPLOY_resnet.md), [`DEPLOY.md`](docs/DEPLOY.md) |
| **Raspberry Pi Pico 2** | RP2350 Cortex-M33 @ 150 MHz (no NPU) | 4 MB Flash, 520 KB SRAM | TensorFlow Lite Micro (`pico-tflmicro`) / Full-INT8 `.tflite` & `.cc` | LEAN rebuilt in Keras (`src/compression/pico_convert.py`) for fused `UNIDIRECTIONAL_SEQUENCE_LSTM` INT8 quantization: **Prune 70%** = 30 KB flash / ~201 KB arena (0.566 macro-F1); **Prune 50%** = 54 KB / ~274 KB arena (0.568). | [`DEPLOY_PICO.md`](docs/DEPLOY_PICO.md) |

---

## Repository Structure

```text
copd-detection-edge-ai/
├── environment.yml                 # Main PyTorch + ONNX + pruning environment (copd-decoder)
├── envs/
│   ├── environment-geta.yml        # Isolated PyTorch 2.3.1 env for GETA (copd-geta)
│   └── environment-tflite.yml      # Isolated TensorFlow 2.21 env for Pico 2 TFLite export (copd-tflite)
├── docs/
│   ├── hashmi_hinojosa_sung_2026_edge_lung_sound_compression.pdf  # Project paper (IEEE format)
│   ├── FULL_RESULTS.md             # Complete machine-generated benchmark tables
│   ├── FINDINGS.md                 # LEAN compression analysis & tool workarounds
│   ├── FINDINGS_resnet.md          # ResNet18 compression analysis & LEAN comparison
│   ├── DEPLOY.md                   # STM32N6 deployment guide (LEAN)
│   ├── DEPLOY_resnet.md            # STM32N6 deployment guide (ResNet18)
│   └── DEPLOY_PICO.md              # Raspberry Pi Pico 2 (TFLM) deployment guide
├── scripts/
│   ├── data-download.py            # Download ICBHI, KAUH (Kaggle) & SPRSound (GitHub)
│   ├── run_lean_training.bat       # Batch script for LEAN baseline training
│   ├── run_resnet_compression.bat  # Full ResNet18 compression pipeline (with `smoke` mode)
│   ├── run_plain_resnet_joint.bat  # Joint compression runs on plain ResNet18
│   └── run_robustness.bat          # Multi-seed, LODO, and distilled-vs-plain sweeps
├── src/
│   ├── data_processing/
│   │   ├── preprocess.py           # ICBHI bandpass, chunking, 1D WAV + 2D log-mel pipeline
│   │   ├── preprocess_extra_datasets.py  # KAUH & SPRSound preprocessing
│   │   └── dataset.py              # Patient-grouped splitting, LODO splits, RespiratoryDataset
│   ├── models/
│   │   ├── lean.py                 # Lightweight CNN + BiLSTM hybrid architecture
│   │   ├── resnet.py               # 1-channel ResNet18
│   │   ├── efficientat.py          # 1-channel MobileNetV3-Small
│   │   ├── ast.py / ast_pretrained.py  # Audio Spectrogram Transformer (scratch & AudioSet)
│   │   └── ssast.py                # Self-Supervised AST (tiny / small / base)
│   ├── training/
│   │   ├── train.py                # Unified training CLI (supports --split_from, --holdout_dataset)
│   │   ├── distill.py              # Logit-caching knowledge distillation trainer
│   │   └── evaluate.py             # Test-set evaluation script
│   ├── compression/
│   │   ├── common.py / evaluate.py / size_table.py  # Shared scoring, FLOPs/BOPs, bootstrap CIs
│   │   ├── run_ptq.py              # FP32 ONNX export & ONNX Runtime INT8 static QDQ
│   │   ├── prune.py / run_prune.py / prune_resnet.py / run_prune_resnet.py  # Structured pruning
│   │   ├── run_hybrid.py / run_hybrid_resnet.py / run_moe.py  # Unstructured AGP + QAT & MoE
│   │   ├── run_geta.py / run_geta_resnet.py / geta_finalize*.py  # GETA joint compression
│   │   ├── run_repq_ast.py         # RepQ-ViT PTQ for AST & SSAST models
│   │   ├── pico_convert.py         # Keras weight-copy & full-INT8 TFLite / C-array builder
│   │   ├── deploy_prep*.py / summarize*.py  # STM32N6 packaging, plots & summary CSVs
│   └── analysis/
│       ├── summarize_results.py    # Baseline summary aggregator
│       └── robustness_summary.py   # Multi-seed, LODO & per-dataset bootstrap tables
└── results/                        # Saved configs, splits, histories, metrics, plots & Pico artifacts
```

---

## Getting Started

### Environments

Create the primary environment (`copd-decoder`), plus the two optional isolated environments required for GETA and Pico 2 TFLite conversion:

```bash
# 1. Main training, ONNX compression, RepQ-ViT, and analysis environment
conda env create -f environment.yml
conda activate copd-decoder

# 2. Optional: GETA joint compression (requires PyTorch <= 2.4 + Microsoft GETA checkout)
conda env create -f envs/environment-geta.yml
git clone https://github.com/microsoft/geta.git third_party/geta

# 3. Optional: Pico 2 / TensorFlow Lite Micro export
conda env create -f envs/environment-tflite.yml
```

> **Note:** Training and distillation scripts (`train.py`, `distill.py`) expect a CUDA-capable GPU.

---

### 1. Data Download & Preprocessing

Download raw datasets (requires Kaggle credentials configured for `kagglehub` and `git` for SPRSound):

```bash
python scripts/data-download.py --dataset all
```

Preprocess each dataset into `data/<Dataset>processed/{1d_wavs, 2d_mels, metadata.csv}`:

```bash
# ICBHI 2017
python src/data_processing/preprocess.py \
    --input_dir data/ICBHIdata/Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files \
    --output_dir data/ICBHIprocessed

# KAUH
python src/data_processing/preprocess_extra_datasets.py \
    --dataset kauh \
    --input_dir data/KAUH \
    --output_dir data/KAUHprocessed

# SPRSound 2022
python src/data_processing/preprocess_extra_datasets.py \
    --dataset sprsound \
    --input_dir data/SPRSound/BioCAS2022 \
    --output_dir data/SPRSoundprocessed
```

---

### 2. Training & Knowledge Distillation

Train any baseline model (`lean`, `efficientat`, `resnet`, `ast`, `ast_pretrained`, `ssast_tiny`, `ssast_small`, `ssast_base`):

```bash
# Train pretrained AST teacher on the combined corpus
python src/training/train.py \
    --model ast_pretrained \
    --dataset combined \
    --batch_size 16 \
    --lr 3e-5 \
    --run_name ast_pretrained_combined

# Train plain ResNet18 on the exact same patient split
python src/training/train.py \
    --model resnet \
    --dataset combined \
    --split_from ast_pretrained_combined \
    --run_name resnet_combined
```

Distill the frozen teacher into a compact student (`resnet`, `efficientat`, `lean`, `ssast_tiny`, `ssast_small`), then evaluate on the test split:

```bash
python src/training/distill.py \
    --teacher_run ast_pretrained_combined \
    --student resnet \
    --run_name resnet_distilled_combined

python src/training/evaluate.py --run_name resnet_distilled_combined
```

To run Leave-One-Dataset-Out evaluation, pass `--dataset combined --holdout_dataset <icbhi|kauh|sprsound>` to `train.py`. Add `--smoke` for a fast 1-epoch end-to-end check.

---

### 3. Compression & Microcontroller Export

All compression scripts run from the repository root. Set `COMPRESSION_RUN` (e.g., `resnet_distilled_combined`, `resnet_combined`, or `resnet_icbhi`) to target a specific trained checkpoint:

```bash
# Verify PyTorch-vs-ONNX FLOPs counter agreement
python src/compression/evaluate.py --selftest

# --- ResNet18 Compression Pipeline ---
# In PowerShell: $env:COMPRESSION_RUN="resnet_distilled_combined"
export COMPRESSION_RUN=resnet_distilled_combined

python src/compression/run_ptq.py
python src/compression/run_prune_resnet.py                 # 0% (control), 30%, 50%, 70%
python src/compression/run_hybrid_resnet.py                # 60% global unstructured pruning + QAT

# GETA joint compression (switch to copd-geta env)
conda run -n copd-geta python src/compression/run_geta_resnet.py --config int8
conda run -n copd-geta python src/compression/run_geta_resnet.py --config mixed

# Finalize GETA subnets, prepare STM32N6 artifacts, and build summary tables
python src/compression/geta_finalize_resnet.py
python src/compression/deploy_prep_resnet.py
python src/compression/summarize_resnet.py
```

For **LEAN** compression + **Pico 2** TFLite Micro conversion:

```bash
python src/compression/run_ptq.py
python src/compression/run_prune.py
python src/compression/run_hybrid.py
python src/compression/pico_convert.py export
conda run -n copd-tflite python src/compression/pico_convert.py convert
python src/compression/pico_convert.py score
```

For **AST / SSAST RepQ-ViT quantization**:

```bash
python src/compression/run_repq_ast.py --run_name ast_pretrained_combined --presets w8a8 w6a6 w4a4
```

Windows batch runners are also provided in `scripts/` (`run_resnet_compression.bat`, `run_plain_resnet_joint.bat`, `run_robustness.bat`, `run_lean_training.bat`).

---

### 4. Analysis & Robustness Tables

```bash
# Consolidate baseline test_metrics.json files into results/baseline_summary.csv
python src/analysis/summarize_results.py

# Compute per-dataset, multi-seed, LODO, and distilled-vs-plain bootstrap tables
python src/analysis/robustness_summary.py
```

---

## Documentation

- [`docs/hashmi_hinojosa_sung_2026_edge_lung_sound_compression.pdf`](docs/hashmi_hinojosa_sung_2026_edge_lung_sound_compression.pdf) — Full IEEE-format paper (*Modern Quantization Algorithms and Knowledge Distillation Techniques Improve Compression on Lung Disease Detection Models*)
- [`docs/FULL_RESULTS.md`](docs/FULL_RESULTS.md) — Complete tables across all baselines, seeds, LODO splits, compression sweeps, and RepQ-ViT runs
- [`docs/FINDINGS.md`](docs/FINDINGS.md) — LEAN compression benchmark findings & tool-level findings
- [`docs/FINDINGS_resnet.md`](docs/FINDINGS_resnet.md) — ResNet18 compression findings & comparison against LEAN
- [`docs/DEPLOY_resnet.md`](docs/DEPLOY_resnet.md) & [`docs/DEPLOY.md`](docs/DEPLOY.md) — STM32N6 (`NUCLEO-N657X0-Q`) deployment and `stedgeai` profiling instructions
- [`docs/DEPLOY_PICO.md`](docs/DEPLOY_PICO.md) — Raspberry Pi Pico 2 (`pico-tflmicro`) build and benchmarking guide

---

## Citation

If you find this code or paper useful in your work, please cite:

```bibtex
@misc{hashmi2026lungcompression,
  title  = {Modern Quantization Algorithms and Knowledge Distillation Techniques Improve Compression on Lung Disease Detection Models},
  author = {Hashmi, Zak and Hinojosa, Jonathan and Sung, Eugenia},
  year   = {2026},
  note   = {ELEC 482, Department of Electrical and Computer Engineering, Rice University},
  url    = {https://github.com/jon-hino/copd-detection-edge-ai}
}
```

---

## License & Acknowledgements

- **License:** Released under the [MIT License](LICENSE).
- **Collaborators:** Built with **Zak Hashmi** and **Eugenia Sung** for **ELEC 482**.
- **Third-Party Methods & Datasets:** Uses [Microsoft GETA](https://github.com/microsoft/geta), [Torch-Pruning](https://github.com/VainF/Torch-Pruning), Hugging Face `transformers` ([MIT AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) & [SSAST](https://huggingface.co/Simon-Kotchou/ssast-small-patch-audioset-16-16)), RepQ-ViT (Li et al., ICCV 2023), and the ICBHI 2017, KAUH, and SPRSound 2022 respiratory sound datasets.
