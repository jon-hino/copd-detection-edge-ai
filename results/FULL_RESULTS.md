# Full results: abnormal lung-sound detection and edge compression

Generated 2026-12-03 08:48 from the files under `results/`. Every number is copied from a results file; nothing is typed in by hand. Sections 1 to 8 cover the models trained on the combined data, sections 9 to 11 the earlier and side benchmarks.

## How to read the tables

- **Task.** Each 5-second chunk is labelled 1 if it contains a crackle or wheeze and 0 otherwise. The label is not a COPD diagnosis.
- **Datasets.** `icbhi` is ICBHI alone. `combined` is ICBHI + KAUH + SPRSound (502 patients, 14,835 chunks). Splits are by patient.
- **macro_f1** is the mean of the F1 scores of the two classes. **sensitivity** and **specificity** treat class 1 (abnormal sound) as positive.
- **Intervals** (`ci95_lo`, `ci95_hi`) are 95% patient-clustered bootstraps: whole patients are resampled 2,000 times, because chunks from one patient overlap.
- **`ci_excludes_zero`** marks a paired difference whose interval does not contain zero.
- **Configurations.** `fp32_baseline`: uncompressed. `int8_ptq`: 8-bit post-training quantization. `prune0_int8`: same retraining as the pruned models with nothing removed, then INT8 (control). `pruneNN_int8`: NN% of channels removed per layer, retrained, then INT8. `hybrid_prune_qat`: unstructured pruning to 60% with quantization-aware training. `geta_int8`: GETA joint structured pruning and 8-bit quantization. `geta_mixed`: GETA with learned 4 to 8 bit widths (simulation only). `geta_mixed_as_int8`: that network stored as a standard INT8 file.
- **Sizes.** `size_kb` is copied from the source tables, where 1 kB is 1,024 bytes. `size_mb` is the same size in megabytes of 1,000,000 bytes.
- A dash means the value does not exist for that row.

## 1. Every trained model (FP32, uncompressed)

One row per training run, scored on that run's own test split. Source: `results/<run>/test_metrics.json`, `config.json`, `history.json` and the split CSVs. The `*_smoke_test` runs are pipeline checks, not results, and are left out.

### 1.1 First baselines

Setup:

| run | model | data | teacher | seed | status | train_chunks | train_patients | test_chunks | test_patients | epochs | best_epoch | best_val_macro_f1 | checkpoint_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_combined | ast | combined |  | 42 | interrupted_recovered | 10,025 | 351 | 2,623 | 76 | 8 | 6 | 0.672 | 341.7 |
| ast_icbhi | ast | icbhi |  | 42 | completed | 4,882 | 88 | 871 | 19 | 10 | 5 | 0.494 | 341.7 |
| efficientat_combined | efficientat | combined |  | 42 | completed | 10,025 | 351 | 2,623 | 76 | 8 | 3 | 0.650 | 6.213 |
| efficientat_icbhi | efficientat | icbhi |  | 42 | completed | 4,882 | 88 | 871 | 19 | 18 | 13 | 0.544 | 6.213 |
| lean_combined | lean | combined |  | 42 | completed | 10,025 | 351 | 2,623 | 76 | 9 | 4 | 0.683 | 0.599 |
| lean_icbhi | lean | icbhi |  | 42 | completed | 4,882 | 88 | 871 | 19 | 13 | 8 | 0.608 | 0.599 |
| resnet_combined | resnet | combined |  | 42 | completed | 10,025 | 351 | 2,623 | 76 | 12 | 7 | 0.718 | 44.76 |
| resnet_icbhi | resnet | icbhi |  | 42 | completed | 4,882 | 88 | 871 | 19 | 11 | 6 | 0.651 | 44.76 |

Test scores:

| run | accuracy | macro_f1 | auroc | sensitivity | specificity | precision | f1_abnormal | test_loss | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_combined | 0.641 | 0.641 | 0.679 | 0.664 | 0.618 | 0.627 | 0.645 | 0.651 | 824 | 509 | 433 | 857 |
| ast_icbhi | 0.498 | 0.493 | 0.547 | 0.354 | 0.678 | 0.578 | 0.439 | 0.688 | 263 | 125 | 312 | 171 |
| efficientat_combined | 0.652 | 0.651 | 0.683 | 0.716 | 0.590 | 0.628 | 0.669 | 0.688 | 786 | 547 | 366 | 924 |
| efficientat_icbhi | 0.504 | 0.501 | 0.532 | 0.530 | 0.472 | 0.555 | 0.542 | 2.778 | 183 | 205 | 227 | 256 |
| lean_combined | 0.653 | 0.653 | 0.648 | 0.650 | 0.656 | 0.646 | 0.648 | 0.652 | 874 | 459 | 452 | 838 |
| lean_icbhi | 0.579 | 0.539 | 0.607 | 0.787 | 0.320 | 0.590 | 0.674 | 0.681 | 124 | 264 | 103 | 380 |
| resnet_combined | 0.726 | 0.725 | 0.801 | 0.718 | 0.733 | 0.722 | 0.720 | 1.129 | 977 | 356 | 364 | 926 |
| resnet_icbhi | 0.662 | 0.646 | 0.680 | 0.791 | 0.503 | 0.664 | 0.722 | 1.732 | 195 | 193 | 101 | 382 |

### 1.2 Pretrained AST, SSAST and the distilled ResNet18

Setup:

| run | model | data | teacher | seed | status | train_chunks | train_patients | test_chunks | test_patients | epochs | best_epoch | best_val_macro_f1 | checkpoint_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_pretrained_combined | ast_pretrained | combined |  | 42 | completed | 10,025 | 351 | 2,623 | 76 | 9 | 4 | 0.747 | 341.7 |
| resnet_distilled_combined | resnet | combined | ast_pretrained_combined | 42 | completed | 10,025 | 351 | 2,623 | 76 | 9 | 4 | 0.733 | 44.76 |
| ssast_base_combined | ssast_base | combined |  | 42 | completed | 10,025 | 351 | 2,623 | 76 | 6 | 1 | 0.713 | 341.3 |
| ssast_small_combined | ssast_small | combined |  | 42 | completed | 10,025 | 351 | 2,623 | 76 | 9 | 4 | 0.743 | 85.78 |
| ssast_tiny_combined | ssast_tiny | combined |  | 42 | completed | 10,025 | 351 | 2,623 | 76 | 8 | 3 | 0.716 | 21.70 |

Test scores:

| run | accuracy | macro_f1 | auroc | sensitivity | specificity | precision | f1_abnormal | test_loss | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_pretrained_combined | 0.761 | 0.761 | 0.831 | 0.791 | 0.731 | 0.740 | 0.765 | 0.691 | 975 | 358 | 269 | 1,021 |
| resnet_distilled_combined | 0.746 | 0.746 | 0.812 | 0.761 | 0.731 | 0.733 | 0.747 | 0.707 | 975 | 358 | 308 | 982 |
| ssast_base_combined | 0.651 | 0.649 | 0.749 | 0.599 | 0.701 | 0.660 | 0.628 | 0.593 | 934 | 399 | 517 | 773 |
| ssast_small_combined | 0.711 | 0.710 | 0.787 | 0.768 | 0.656 | 0.683 | 0.723 | 0.557 | 874 | 459 | 299 | 991 |
| ssast_tiny_combined | 0.684 | 0.680 | 0.777 | 0.582 | 0.782 | 0.721 | 0.644 | 0.582 | 1,043 | 290 | 539 | 751 |

### 1.3 Extra training seeds (plain and distilled ResNet18)

All use the patient split of `ast_pretrained_combined` (seed 42); the seed changes only weight initialisation and batch order. The seed-42 pair is `resnet_combined` and `resnet_distilled_combined` in 1.1 and 1.2.

Setup:

| run | model | data | teacher | seed | status | train_chunks | train_patients | test_chunks | test_patients | epochs | best_epoch | best_val_macro_f1 | checkpoint_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet_combined_s0 | resnet | combined (seed-42 split) |  | 0 | completed | 10,025 | 351 | 2,623 | 76 | 10 | 5 | 0.726 | 44.76 |
| resnet_combined_s1 | resnet | combined (seed-42 split) |  | 1 | completed | 10,025 | 351 | 2,623 | 76 | 7 | 2 | 0.729 | 44.76 |
| resnet_combined_s2 | resnet | combined (seed-42 split) |  | 2 | completed | 10,025 | 351 | 2,623 | 76 | 8 | 3 | 0.724 | 44.76 |
| resnet_combined_s3 | resnet | combined (seed-42 split) |  | 3 | completed | 10,025 | 351 | 2,623 | 76 | 7 | 2 | 0.740 | 44.76 |
| resnet_distilled_combined_s0 | resnet | combined (seed-42 split) | ast_pretrained_combined | 0 | completed | 10,025 | 351 | 2,623 | 76 | 7 | 2 | 0.747 | 44.76 |
| resnet_distilled_combined_s1 | resnet | combined (seed-42 split) | ast_pretrained_combined | 1 | completed | 10,025 | 351 | 2,623 | 76 | 21 | 16 | 0.746 | 44.76 |
| resnet_distilled_combined_s2 | resnet | combined (seed-42 split) | ast_pretrained_combined | 2 | completed | 10,025 | 351 | 2,623 | 76 | 19 | 14 | 0.741 | 44.76 |
| resnet_distilled_combined_s3 | resnet | combined (seed-42 split) | ast_pretrained_combined | 3 | completed | 10,025 | 351 | 2,623 | 76 | 6 | 1 | 0.744 | 44.76 |

Test scores:

| run | accuracy | macro_f1 | auroc | sensitivity | specificity | precision | f1_abnormal | test_loss | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet_combined_s0 | 0.728 | 0.728 | 0.792 | 0.744 | 0.712 | 0.714 | 0.729 | 0.920 | 949 | 384 | 330 | 960 |
| resnet_combined_s1 | 0.745 | 0.745 | 0.816 | 0.770 | 0.721 | 0.727 | 0.748 | 0.592 | 961 | 372 | 297 | 993 |
| resnet_combined_s2 | 0.748 | 0.748 | 0.811 | 0.740 | 0.755 | 0.745 | 0.743 | 0.641 | 1,006 | 327 | 335 | 955 |
| resnet_combined_s3 | 0.741 | 0.741 | 0.820 | 0.750 | 0.732 | 0.730 | 0.740 | 0.612 | 976 | 357 | 323 | 967 |
| resnet_distilled_combined_s0 | 0.764 | 0.764 | 0.831 | 0.802 | 0.728 | 0.740 | 0.770 | 0.585 | 970 | 363 | 256 | 1,034 |
| resnet_distilled_combined_s1 | 0.758 | 0.757 | 0.830 | 0.750 | 0.764 | 0.755 | 0.753 | 0.653 | 1,019 | 314 | 322 | 968 |
| resnet_distilled_combined_s2 | 0.751 | 0.751 | 0.836 | 0.762 | 0.740 | 0.740 | 0.751 | 0.609 | 987 | 346 | 307 | 983 |
| resnet_distilled_combined_s3 | 0.718 | 0.718 | 0.778 | 0.757 | 0.680 | 0.696 | 0.725 | 0.709 | 906 | 427 | 313 | 977 |

### 1.4 Leave-one-dataset-out runs

Trained on two datasets; the test split is the whole third dataset.

Setup:

| run | model | data | teacher | seed | status | train_chunks | train_patients | test_chunks | test_patients | epochs | best_epoch | best_val_macro_f1 | checkpoint_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_pretrained_lodo_icbhi | ast_pretrained | combined, icbhi held out |  | 42 | completed | 6,855 | 319 | 6,905 | 126 | 17 | 12 | 0.842 | 341.7 |
| ast_pretrained_lodo_kauh | ast_pretrained | combined, kauh held out |  | 42 | completed | 11,253 | 351 | 1,506 | 88 | 9 | 4 | 0.725 | 341.7 |
| ast_pretrained_lodo_sprsound | ast_pretrained | combined, sprsound held out |  | 42 | completed | 7,115 | 181 | 6,424 | 288 | 15 | 10 | 0.644 | 341.7 |
| resnet_distilled_lodo_icbhi | resnet | combined, icbhi held out | ast_pretrained_lodo_icbhi | 42 | completed | 6,855 | 319 | 6,905 | 126 | 16 | 11 | 0.842 | 44.76 |
| resnet_distilled_lodo_kauh | resnet | combined, kauh held out | ast_pretrained_lodo_kauh | 42 | completed | 11,253 | 351 | 1,506 | 88 | 26 | 21 | 0.719 | 44.76 |
| resnet_distilled_lodo_sprsound | resnet | combined, sprsound held out | ast_pretrained_lodo_sprsound | 42 | completed | 7,115 | 181 | 6,424 | 288 | 7 | 2 | 0.633 | 44.76 |
| resnet_lodo_icbhi | resnet | combined, icbhi held out |  | 42 | completed | 6,855 | 319 | 6,905 | 126 | 16 | 11 | 0.822 | 44.76 |
| resnet_lodo_kauh | resnet | combined, kauh held out |  | 42 | completed | 11,253 | 351 | 1,506 | 88 | 8 | 3 | 0.707 | 44.76 |
| resnet_lodo_sprsound | resnet | combined, sprsound held out |  | 42 | completed | 7,115 | 181 | 6,424 | 288 | 15 | 10 | 0.644 | 44.76 |

Test scores:

| run | accuracy | macro_f1 | auroc | sensitivity | specificity | precision | f1_abnormal | test_loss | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_pretrained_lodo_icbhi | 0.578 | 0.575 | 0.648 | 0.411 | 0.821 | 0.768 | 0.535 | 3.121 | 2,317 | 506 | 2,406 | 1,676 |
| ast_pretrained_lodo_kauh | 0.676 | 0.674 | 0.754 | 0.623 | 0.759 | 0.801 | 0.701 | 0.729 | 446 | 142 | 346 | 572 |
| ast_pretrained_lodo_sprsound | 0.387 | 0.383 | 0.724 | 0.938 | 0.204 | 0.281 | 0.433 | 2.702 | 985 | 3,839 | 99 | 1,501 |
| resnet_distilled_lodo_icbhi | 0.490 | 0.461 | 0.599 | 0.219 | 0.882 | 0.728 | 0.336 | 3.810 | 2,489 | 334 | 3,189 | 893 |
| resnet_distilled_lodo_kauh | 0.643 | 0.639 | 0.697 | 0.615 | 0.685 | 0.753 | 0.677 | 0.751 | 403 | 185 | 353 | 565 |
| resnet_distilled_lodo_sprsound | 0.356 | 0.352 | 0.548 | 0.877 | 0.183 | 0.263 | 0.404 | 3.064 | 884 | 3,940 | 196 | 1,404 |
| resnet_lodo_icbhi | 0.477 | 0.447 | 0.592 | 0.205 | 0.871 | 0.696 | 0.317 | 5.059 | 2,458 | 365 | 3,245 | 837 |
| resnet_lodo_kauh | 0.585 | 0.584 | 0.634 | 0.512 | 0.699 | 0.726 | 0.601 | 1.000 | 411 | 177 | 448 | 470 |
| resnet_lodo_sprsound | 0.412 | 0.412 | 0.575 | 0.800 | 0.283 | 0.270 | 0.404 | 3.633 | 1,367 | 3,457 | 320 | 1,280 |

## 2. Scores by source dataset (FP32 models)

Each model's test predictions, pooled (`ALL`) and split by the dataset each test chunk came from. `majority_class_accuracy` is the accuracy of always predicting the more common class in that subset. Source: `results/robustness/runs_by_dataset.csv`.

| run | role | subset | n | patients | positive_rate | majority_class_accuracy | accuracy | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ast_pretrained_combined | teacher_ast | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.761 | 0.761 | 0.696 | 0.820 | 0.831 | 0.791 | 0.731 |
| ast_pretrained_combined | teacher_ast | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.680 | 0.633 | 0.568 | 0.681 | 0.697 | 0.812 | 0.446 |
| ast_pretrained_combined | teacher_ast | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.861 | 0.821 | 0.479 | 0.948 | 0.903 | 0.851 | 0.897 |
| ast_pretrained_combined | teacher_ast | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.848 | 0.800 | 0.719 | 0.842 | 0.881 | 0.697 | 0.900 |
| resnet_combined | resnet_plain | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.726 | 0.725 | 0.665 | 0.781 | 0.801 | 0.718 | 0.733 |
| resnet_combined | resnet_plain | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.612 | 0.572 | 0.520 | 0.616 | 0.632 | 0.717 | 0.426 |
| resnet_combined | resnet_plain | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.811 | 0.727 | 0.478 | 0.846 | 0.841 | 0.872 | 0.590 |
| resnet_combined | resnet_plain | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.856 | 0.801 | 0.736 | 0.832 | 0.867 | 0.643 | 0.930 |
| resnet_distilled_combined | resnet_distilled | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.746 | 0.746 | 0.692 | 0.798 | 0.812 | 0.761 | 0.731 |
| resnet_distilled_combined | resnet_distilled | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.661 | 0.631 | 0.566 | 0.677 | 0.656 | 0.739 | 0.523 |
| resnet_distilled_combined | resnet_distilled | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.861 | 0.793 | 0.487 | 0.902 | 0.932 | 0.915 | 0.667 |
| resnet_distilled_combined | resnet_distilled | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.836 | 0.794 | 0.708 | 0.845 | 0.886 | 0.755 | 0.864 |
| resnet_combined_s0 | resnet_plain | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.728 | 0.728 | 0.671 | 0.783 | 0.792 | 0.744 | 0.712 |
| resnet_combined_s0 | resnet_plain | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.635 | 0.587 | 0.533 | 0.630 | 0.623 | 0.766 | 0.404 |
| resnet_combined_s0 | resnet_plain | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.811 | 0.775 | 0.456 | 0.919 | 0.903 | 0.773 | 0.949 |
| resnet_combined_s0 | resnet_plain | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.832 | 0.778 | 0.705 | 0.822 | 0.840 | 0.661 | 0.891 |
| resnet_distilled_combined_s0 | resnet_distilled | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.764 | 0.764 | 0.697 | 0.825 | 0.831 | 0.802 | 0.728 |
| resnet_distilled_combined_s0 | resnet_distilled | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.672 | 0.616 | 0.544 | 0.667 | 0.667 | 0.825 | 0.402 |
| resnet_distilled_combined_s0 | resnet_distilled | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.867 | 0.817 | 0.485 | 0.932 | 0.905 | 0.887 | 0.795 |
| resnet_distilled_combined_s0 | resnet_distilled | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.864 | 0.816 | 0.756 | 0.862 | 0.881 | 0.686 | 0.926 |
| resnet_combined_s1 | resnet_plain | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.745 | 0.745 | 0.673 | 0.808 | 0.816 | 0.770 | 0.721 |
| resnet_combined_s1 | resnet_plain | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.659 | 0.605 | 0.525 | 0.663 | 0.654 | 0.806 | 0.400 |
| resnet_combined_s1 | resnet_plain | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.817 | 0.722 | 0.482 | 0.830 | 0.845 | 0.894 | 0.538 |
| resnet_combined_s1 | resnet_plain | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.842 | 0.778 | 0.681 | 0.831 | 0.862 | 0.592 | 0.929 |
| resnet_distilled_combined_s1 | resnet_distilled | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.758 | 0.757 | 0.697 | 0.814 | 0.831 | 0.750 | 0.764 |
| resnet_distilled_combined_s1 | resnet_distilled | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.671 | 0.642 | 0.580 | 0.696 | 0.684 | 0.748 | 0.535 |
| resnet_distilled_combined_s1 | resnet_distilled | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.844 | 0.786 | 0.481 | 0.906 | 0.920 | 0.872 | 0.744 |
| resnet_distilled_combined_s1 | resnet_distilled | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.853 | 0.806 | 0.725 | 0.857 | 0.895 | 0.697 | 0.907 |
| resnet_combined_s2 | resnet_plain | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.748 | 0.748 | 0.698 | 0.796 | 0.811 | 0.740 | 0.755 |
| resnet_combined_s2 | resnet_plain | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.665 | 0.645 | 0.587 | 0.689 | 0.680 | 0.705 | 0.594 |
| resnet_combined_s2 | resnet_plain | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.850 | 0.740 | 0.493 | 0.838 | 0.838 | 0.957 | 0.462 |
| resnet_combined_s2 | resnet_plain | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.836 | 0.793 | 0.711 | 0.831 | 0.876 | 0.740 | 0.869 |
| resnet_distilled_combined_s2 | resnet_distilled | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.751 | 0.751 | 0.688 | 0.807 | 0.836 | 0.762 | 0.740 |
| resnet_distilled_combined_s2 | resnet_distilled | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.663 | 0.627 | 0.560 | 0.668 | 0.697 | 0.766 | 0.483 |
| resnet_distilled_combined_s2 | resnet_distilled | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.883 | 0.841 | 0.482 | 0.956 | 0.942 | 0.894 | 0.846 |
| resnet_distilled_combined_s2 | resnet_distilled | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.840 | 0.790 | 0.706 | 0.840 | 0.879 | 0.682 | 0.895 |
| resnet_combined_s3 | resnet_plain | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.741 | 0.741 | 0.660 | 0.810 | 0.820 | 0.750 | 0.732 |
| resnet_combined_s3 | resnet_plain | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.642 | 0.579 | 0.494 | 0.656 | 0.638 | 0.805 | 0.354 |
| resnet_combined_s3 | resnet_plain | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.861 | 0.813 | 0.480 | 0.951 | 0.899 | 0.872 | 0.821 |
| resnet_combined_s3 | resnet_plain | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.847 | 0.768 | 0.698 | 0.824 | 0.873 | 0.513 | 0.962 |
| resnet_distilled_combined_s3 | resnet_distilled | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.718 | 0.718 | 0.638 | 0.792 | 0.778 | 0.757 | 0.680 |
| resnet_distilled_combined_s3 | resnet_distilled | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.606 | 0.528 | 0.445 | 0.611 | 0.563 | 0.792 | 0.277 |
| resnet_distilled_combined_s3 | resnet_distilled | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.867 | 0.827 | 0.475 | 0.949 | 0.923 | 0.858 | 0.897 |
| resnet_distilled_combined_s3 | resnet_distilled | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.836 | 0.772 | 0.698 | 0.820 | 0.863 | 0.596 | 0.919 |
| ast_pretrained_lodo_icbhi | teacher_ast | ALL | 6,905 | 126 | 0.591 | 0.591 | 0.578 | 0.575 | 0.525 | 0.630 | 0.648 | 0.411 | 0.821 |
| ast_pretrained_lodo_icbhi | teacher_ast | ICBHIprocessed | 6,905 | 126 | 0.591 | 0.591 | 0.578 | 0.575 | 0.525 | 0.630 | 0.648 | 0.411 | 0.821 |
| resnet_lodo_icbhi | resnet_plain | ALL | 6,905 | 126 | 0.591 | 0.591 | 0.477 | 0.447 | 0.379 | 0.520 | 0.592 | 0.205 | 0.871 |
| resnet_lodo_icbhi | resnet_plain | ICBHIprocessed | 6,905 | 126 | 0.591 | 0.591 | 0.477 | 0.447 | 0.379 | 0.520 | 0.592 | 0.205 | 0.871 |
| resnet_distilled_lodo_icbhi | resnet_distilled | ALL | 6,905 | 126 | 0.591 | 0.591 | 0.490 | 0.461 | 0.400 | 0.527 | 0.599 | 0.219 | 0.882 |
| resnet_distilled_lodo_icbhi | resnet_distilled | ICBHIprocessed | 6,905 | 126 | 0.591 | 0.591 | 0.490 | 0.461 | 0.400 | 0.527 | 0.599 | 0.219 | 0.882 |
| ast_pretrained_lodo_kauh | teacher_ast | ALL | 1,506 | 88 | 0.610 | 0.610 | 0.676 | 0.674 | 0.592 | 0.744 | 0.754 | 0.623 | 0.758 |
| ast_pretrained_lodo_kauh | teacher_ast | KAUHprocessed | 1,506 | 88 | 0.610 | 0.610 | 0.676 | 0.674 | 0.592 | 0.744 | 0.754 | 0.623 | 0.758 |
| resnet_lodo_kauh | resnet_plain | ALL | 1,506 | 88 | 0.610 | 0.610 | 0.585 | 0.584 | 0.525 | 0.638 | 0.634 | 0.512 | 0.699 |
| resnet_lodo_kauh | resnet_plain | KAUHprocessed | 1,506 | 88 | 0.610 | 0.610 | 0.585 | 0.584 | 0.525 | 0.638 | 0.634 | 0.512 | 0.699 |
| resnet_distilled_lodo_kauh | resnet_distilled | ALL | 1,506 | 88 | 0.610 | 0.610 | 0.643 | 0.639 | 0.574 | 0.697 | 0.697 | 0.615 | 0.685 |
| resnet_distilled_lodo_kauh | resnet_distilled | KAUHprocessed | 1,506 | 88 | 0.610 | 0.610 | 0.643 | 0.639 | 0.574 | 0.697 | 0.697 | 0.615 | 0.685 |
| ast_pretrained_lodo_sprsound | teacher_ast | ALL | 6,424 | 288 | 0.249 | 0.751 | 0.387 | 0.383 | 0.346 | 0.419 | 0.724 | 0.938 | 0.204 |
| ast_pretrained_lodo_sprsound | teacher_ast | SPRSoundprocessed | 6,424 | 288 | 0.249 | 0.751 | 0.387 | 0.383 | 0.346 | 0.419 | 0.724 | 0.938 | 0.204 |
| resnet_lodo_sprsound | resnet_plain | ALL | 6,424 | 288 | 0.249 | 0.751 | 0.412 | 0.412 | 0.377 | 0.443 | 0.575 | 0.800 | 0.283 |
| resnet_lodo_sprsound | resnet_plain | SPRSoundprocessed | 6,424 | 288 | 0.249 | 0.751 | 0.412 | 0.412 | 0.377 | 0.443 | 0.575 | 0.800 | 0.283 |
| resnet_distilled_lodo_sprsound | resnet_distilled | ALL | 6,424 | 288 | 0.249 | 0.751 | 0.356 | 0.352 | 0.316 | 0.385 | 0.548 | 0.877 | 0.183 |
| resnet_distilled_lodo_sprsound | resnet_distilled | SPRSoundprocessed | 6,424 | 288 | 0.249 | 0.751 | 0.356 | 0.352 | 0.316 | 0.385 | 0.548 | 0.877 | 0.183 |

## 3. Plain vs distilled ResNet18 over five training seeds

Same patient split and the same teacher for every seed. `mean` and `std` rows summarise the five seeds. The interval on the `mean` row is a paired patient bootstrap of the seed-averaged difference (distilled minus plain). On `std` rows the difference columns hold the standard deviation of the per-seed differences. Source: `results/robustness/seeds.csv`.

### 3.1 ALL

| seed | plain_macro_f1 | distilled_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | plain_auroc | distilled_auroc | auroc_diff | auroc_diff_ci95_lo | auroc_diff_ci95_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.725 | 0.746 | 0.021 | – | – | 0.801 | 0.812 | 0.011 | – | – |
| 0 | 0.728 | 0.764 | 0.036 | – | – | 0.792 | 0.831 | 0.039 | – | – |
| 1 | 0.745 | 0.757 | 0.013 | – | – | 0.816 | 0.831 | 0.014 | – | – |
| 2 | 0.748 | 0.751 | 0.004 | – | – | 0.811 | 0.836 | 0.025 | – | – |
| 3 | 0.741 | 0.718 | -0.023 | – | – | 0.820 | 0.778 | -0.042 | – | – |
| mean | 0.737 | 0.747 | 0.010 | -0.006 | 0.023 | 0.808 | 0.818 | 0.009 | -0.001 | 0.021 |
| std | 0.010 | 0.018 | 0.022 | – | – | 0.012 | 0.024 | 0.031 | – | – |

### 3.2 ICBHIprocessed

| seed | plain_macro_f1 | distilled_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | plain_auroc | distilled_auroc | auroc_diff | auroc_diff_ci95_lo | auroc_diff_ci95_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.572 | 0.631 | 0.059 | – | – | 0.632 | 0.656 | 0.023 | – | – |
| 0 | 0.587 | 0.616 | 0.029 | – | – | 0.623 | 0.667 | 0.044 | – | – |
| 1 | 0.605 | 0.642 | 0.037 | – | – | 0.654 | 0.684 | 0.030 | – | – |
| 2 | 0.645 | 0.627 | -0.019 | – | – | 0.680 | 0.697 | 0.017 | – | – |
| 3 | 0.579 | 0.528 | -0.051 | – | – | 0.638 | 0.563 | -0.075 | – | – |
| mean | 0.598 | 0.609 | 0.011 | -0.008 | 0.030 | 0.646 | 0.653 | 0.008 | -0.014 | 0.027 |
| std | 0.029 | 0.046 | 0.045 | – | – | 0.022 | 0.053 | 0.047 | – | – |

### 3.3 KAUHprocessed

| seed | plain_macro_f1 | distilled_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | plain_auroc | distilled_auroc | auroc_diff | auroc_diff_ci95_lo | auroc_diff_ci95_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.727 | 0.793 | 0.067 | – | – | 0.841 | 0.932 | 0.091 | – | – |
| 0 | 0.775 | 0.817 | 0.042 | – | – | 0.903 | 0.905 | 0.002 | – | – |
| 1 | 0.722 | 0.786 | 0.064 | – | – | 0.845 | 0.920 | 0.075 | – | – |
| 2 | 0.740 | 0.841 | 0.101 | – | – | 0.838 | 0.942 | 0.104 | – | – |
| 3 | 0.813 | 0.827 | 0.014 | – | – | 0.899 | 0.923 | 0.023 | – | – |
| mean | 0.756 | 0.813 | 0.057 | 0.004 | 0.105 | 0.865 | 0.924 | 0.059 | -0.001 | 0.148 |
| std | 0.038 | 0.023 | 0.032 | – | – | 0.033 | 0.014 | 0.044 | – | – |

### 3.4 SPRSoundprocessed

| seed | plain_macro_f1 | distilled_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | plain_auroc | distilled_auroc | auroc_diff | auroc_diff_ci95_lo | auroc_diff_ci95_hi |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.801 | 0.794 | -0.007 | – | – | 0.867 | 0.886 | 0.019 | – | – |
| 0 | 0.778 | 0.816 | 0.038 | – | – | 0.840 | 0.881 | 0.041 | – | – |
| 1 | 0.778 | 0.806 | 0.028 | – | – | 0.862 | 0.895 | 0.033 | – | – |
| 2 | 0.793 | 0.790 | -0.003 | – | – | 0.876 | 0.879 | 0.003 | – | – |
| 3 | 0.768 | 0.772 | 0.004 | – | – | 0.873 | 0.863 | -0.010 | – | – |
| mean | 0.784 | 0.796 | 0.012 | -0.023 | 0.045 | 0.863 | 0.881 | 0.017 | 0.005 | 0.035 |
| std | 0.013 | 0.017 | 0.020 | – | – | 0.014 | 0.012 | 0.021 | – | – |

## 4. Leave one dataset out

`lodo_*`: the model never saw the held-out dataset in training and is tested on all of it. `in_distribution_*`: the matching model trained on all three datasets, scored on its test patients from that same dataset. The two are different patient sets, and the leave-one-out models train on less data, so the drop is not a paired comparison. Source: `results/robustness/lodo.csv`.

### 4.1 Held-out dataset scores

| holdout | model | n | patients | positive_rate | majority_class_accuracy | accuracy | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| icbhi | teacher_ast | 6,905 | 126 | 0.591 | 0.591 | 0.578 | 0.575 | 0.525 | 0.630 | 0.648 | 0.411 | 0.821 |
| icbhi | resnet_plain | 6,905 | 126 | 0.591 | 0.591 | 0.477 | 0.447 | 0.379 | 0.520 | 0.592 | 0.205 | 0.871 |
| icbhi | resnet_distilled | 6,905 | 126 | 0.591 | 0.591 | 0.490 | 0.461 | 0.400 | 0.527 | 0.599 | 0.219 | 0.882 |
| kauh | teacher_ast | 1,506 | 88 | 0.610 | 0.610 | 0.676 | 0.674 | 0.592 | 0.744 | 0.754 | 0.623 | 0.758 |
| kauh | resnet_plain | 1,506 | 88 | 0.610 | 0.610 | 0.585 | 0.584 | 0.525 | 0.638 | 0.634 | 0.512 | 0.699 |
| kauh | resnet_distilled | 1,506 | 88 | 0.610 | 0.610 | 0.643 | 0.639 | 0.574 | 0.697 | 0.697 | 0.615 | 0.685 |
| sprsound | teacher_ast | 6,424 | 288 | 0.249 | 0.751 | 0.387 | 0.383 | 0.346 | 0.419 | 0.724 | 0.938 | 0.204 |
| sprsound | resnet_plain | 6,424 | 288 | 0.249 | 0.751 | 0.412 | 0.412 | 0.377 | 0.443 | 0.575 | 0.800 | 0.283 |
| sprsound | resnet_distilled | 6,424 | 288 | 0.249 | 0.751 | 0.356 | 0.352 | 0.316 | 0.385 | 0.548 | 0.877 | 0.183 |

### 4.2 In-distribution reference and drop

| holdout | model | n | patients | positive_rate | majority_class_accuracy | accuracy | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | sensitivity | specificity | macro_f1_drop | auroc_drop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| icbhi | teacher_ast | 1,367 | 27 | 0.638 | 0.638 | 0.680 | 0.633 | 0.568 | 0.681 | 0.697 | 0.812 | 0.446 | 0.058 | 0.049 |
| icbhi | resnet_plain | 1,367 | 27 | 0.638 | 0.638 | 0.612 | 0.572 | 0.520 | 0.616 | 0.632 | 0.717 | 0.426 | 0.126 | 0.041 |
| icbhi | resnet_distilled | 1,367 | 27 | 0.638 | 0.638 | 0.661 | 0.631 | 0.566 | 0.677 | 0.656 | 0.739 | 0.523 | 0.170 | 0.057 |
| kauh | teacher_ast | 180 | 10 | 0.783 | 0.783 | 0.861 | 0.821 | 0.479 | 0.948 | 0.903 | 0.851 | 0.897 | 0.148 | 0.149 |
| kauh | resnet_plain | 180 | 10 | 0.783 | 0.783 | 0.811 | 0.727 | 0.478 | 0.846 | 0.841 | 0.872 | 0.590 | 0.142 | 0.207 |
| kauh | resnet_distilled | 180 | 10 | 0.783 | 0.783 | 0.861 | 0.793 | 0.487 | 0.902 | 0.932 | 0.915 | 0.667 | 0.155 | 0.234 |
| sprsound | teacher_ast | 1,076 | 39 | 0.257 | 0.743 | 0.848 | 0.800 | 0.719 | 0.842 | 0.881 | 0.697 | 0.900 | 0.417 | 0.157 |
| sprsound | resnet_plain | 1,076 | 39 | 0.257 | 0.743 | 0.856 | 0.801 | 0.736 | 0.832 | 0.867 | 0.643 | 0.930 | 0.389 | 0.292 |
| sprsound | resnet_distilled | 1,076 | 39 | 0.257 | 0.743 | 0.836 | 0.794 | 0.708 | 0.845 | 0.886 | 0.755 | 0.864 | 0.443 | 0.339 |

## 5. Compression of the distilled ResNet18 (combined data)

Starting model: `resnet_distilled_combined`. Test set: 2,623 chunks from 76 patients. Source: `results/compression_resnet_distilled_combined/summary.csv` and `pairwise_comparisons.csv`.

### 5.1 Accuracy

`delta_macro_f1_vs_fp32` and its interval are a paired patient bootstrap against the FP32 baseline row.

| key | method | family | deployable | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | delta_macro_f1_vs_fp32 | delta_ci95_lo | delta_ci95_hi | accuracy | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | FP32 ResNet18 baseline | baseline | y | 0.746 | 0.692 | 0.797 | – | – | – | 0.746 | 0.760 | 0.731 |
| int8_ptq | INT8 PTQ | baseline | y | 0.744 | 0.686 | 0.798 | -0.001 | -0.011 | 0.007 | 0.745 | 0.775 | 0.715 |
| prune0_int8 | Fine-tune only -> INT8 (control, no pruning) | sequential | y | 0.724 | 0.668 | 0.778 | -0.022 | -0.051 | 0.010 | 0.724 | 0.718 | 0.729 |
| prune30_int8 | Prune 30% -> INT8 | sequential | y | 0.742 | 0.689 | 0.794 | -0.004 | -0.038 | 0.026 | 0.744 | 0.657 | 0.829 |
| prune50_int8 | Prune 50% -> INT8 | sequential | y | 0.705 | 0.641 | 0.765 | -0.040 | -0.073 | -0.009 | 0.705 | 0.726 | 0.686 |
| prune70_int8 | Prune 70% -> INT8 | sequential | y | 0.678 | 0.606 | 0.744 | -0.067 | -0.111 | -0.029 | 0.679 | 0.717 | 0.641 |
| geta_mixed | GETA-mixed (4-8 bit) | joint-geta | n | 0.722 | 0.668 | 0.773 | -0.023 | -0.050 | 0.001 | 0.722 | 0.759 | 0.687 |
| geta_mixed_as_int8 | GETA-mixed forced into INT8 | joint-geta | y | 0.694 | 0.636 | 0.744 | -0.052 | -0.081 | -0.026 | 0.698 | 0.824 | 0.576 |
| geta_int8 | GETA-INT8 | joint-geta | y | 0.735 | 0.659 | 0.805 | -0.011 | -0.054 | 0.025 | 0.735 | 0.781 | 0.691 |
| hybrid_prune_qat | Hybrid (prune+QAT) | joint-hybrid | y | 0.728 | 0.682 | 0.773 | -0.018 | -0.040 | 0.007 | 0.728 | 0.700 | 0.755 |

### 5.2 Size and compute

`flash_kb_est` and `ram_kb_est` are estimates from the model file, and the two `fits_*` columns are derived from them. No board measurements exist yet: every measured-latency, measured-memory and energy column in the source file is empty.

| key | size_kb | size_mb | size_basis | params_nonzero | params_total | size_kb_sparse_theoretical | flops_millions | bops_millions | flash_kb_est | ram_kb_est | fits_stm32n6 | fits_pico2 | host_latency_ms_onnxruntime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 43,632.1 | 44.68 | ONNX file | 11,166,466 | 11,166,466 | 43,619 | 707.9 | 707.9 | 43,619 | 1,584 | yes | no | 13.53 |
| int8_ptq | 11,024.6 | 11.29 | ONNX file | 10,939,442 | 11,166,466 | 10,683 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.70 |
| prune0_int8 | 11,024.7 | 11.29 | ONNX file | 10,940,997 | 11,166,466 | 10,684.6 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.76 |
| prune30_int8 | 5,423.9 | 5.554 | ONNX file | 5,347,218 | 5,454,612 | 5,221.9 | 345.1 | 21.57 | 5,379.3 | 272.2 | yes | no | 6.989 |
| prune50_int8 | 2,810.7 | 2.878 | ONNX file | 2,740,163 | 2,793,858 | 2,675.9 | 180.9 | 11.31 | 2,766.1 | 198.0 | yes | yes | 3.812 |
| prune70_int8 | 1,038.8 | 1.064 | ONNX file | 976,439 | 995,028 | 953.6 | 65.88 | 4.118 | 994.2 | 117.6 | yes | yes | 2.239 |
| geta_mixed | 966.6 | 0.990 | theoretical params x bits / 8 | 1,288,601 | 1,672,024 | 768.0 | 397.0 | 20.11 | – | – | – | – | – |
| geta_mixed_as_int8 | 1,747.3 | 1.789 | ONNX file | 1,288,593 | 1,672,024 | 1,258.4 | 397.0 | 24.81 | 1,681.0 | 396.0 | yes | yes | 3.627 |
| geta_int8 | 2,135.9 | 2.187 | ONNX file | 1,966,859 | 2,069,788 | 1,920.8 | 394.6 | 24.66 | 2,069.6 | 396.0 | yes | yes | 3.564 |
| hybrid_prune_qat | 11,024.7 | 11.29 | ONNX file | 4,469,460 | 11,166,466 | 4,364.7 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.63 |

### 5.3 Notes per configuration

| key | notes |
|---|---|
| int8_ptq | every weight-bearing layer is INT8 |
| prune0_int8 | control: same fine-tuning recipe as the pruned models, nothing removed; isolates the effect of the extra fine-tuning |
| geta_mixed | NOT deployable as-is: per-layer sub-8-bit weights from a learned non-linear quantizer; accuracy from GETA fake-quant simulation; size theoretical (params x bits / 8) |
| geta_mixed_as_int8 | what you would flash: sub-8-bit size advantage is lost |
| geta_int8 | GETA's construct_subnet() output does not run; zeroed channels sliced with torch-pruning; learned input clips kept as ONNX Clip |
| hybrid_prune_qat | unstructured sparsity: dense kernels still execute/store every zero; only *_sparse_theoretical shrinks |

### 5.4 Pairwise comparisons

Macro-F1 of `a` minus macro-F1 of `b` on the same test chunks, with a paired patient-bootstrap interval. `prediction_agreement` is the share of chunks where the two models give the same answer.

| a | b | macro_f1_a_minus_b | ci95_lo | ci95_hi | ci_excludes_zero | prediction_agreement |
|---|---|---|---|---|---|---|
| int8_ptq | fp32_baseline | -0.001 | -0.011 | 0.007 | no | 0.974 |
| prune0_int8 | int8_ptq | -0.021 | -0.049 | 0.010 | no | 0.836 |
| prune30_int8 | prune0_int8 | 0.018 | -0.010 | 0.046 | no | 0.773 |
| prune50_int8 | prune0_int8 | -0.018 | -0.049 | 0.017 | no | 0.750 |
| prune70_int8 | prune0_int8 | -0.045 | -0.087 | -0.005 | yes | 0.715 |
| geta_int8 | prune70_int8 | 0.056 | 0.023 | 0.086 | yes | 0.780 |
| geta_int8 | prune50_int8 | 0.029 | -0.006 | 0.063 | no | 0.777 |
| geta_int8 | prune30_int8 | -0.007 | -0.043 | 0.027 | no | 0.785 |
| geta_int8 | prune0_int8 | 0.011 | -0.037 | 0.055 | no | 0.761 |
| geta_int8 | int8_ptq | -0.010 | -0.047 | 0.023 | no | 0.812 |
| hybrid_prune_qat | prune50_int8 | 0.022 | -0.011 | 0.063 | no | 0.754 |
| hybrid_prune_qat | prune0_int8 | 0.004 | -0.021 | 0.035 | no | 0.826 |
| hybrid_prune_qat | int8_ptq | -0.017 | -0.041 | 0.013 | no | 0.856 |
| geta_int8 | geta_int8_sim | -0.001 | -0.010 | 0.008 | no | 0.973 |
| geta_mixed | geta_int8 | -0.013 | -0.049 | 0.023 | no | 0.803 |
| geta_mixed_as_int8 | geta_mixed | -0.028 | -0.052 | -0.001 | yes | 0.806 |
| fp32_baseline | fp32_torch_gpu | -0.000 | -0.002 | 0.001 | no | 0.999 |

## 6. Compression of the plain ResNet18 (combined data)

Starting model: `resnet_combined`. Same test set as section 5. Source: `results/compression_resnet_combined/summary.csv` and `pairwise_comparisons.csv`.

### 6.1 Accuracy

`delta_macro_f1_vs_fp32` and its interval are a paired patient bootstrap against the FP32 baseline row.

| key | method | family | deployable | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | delta_macro_f1_vs_fp32 | delta_ci95_lo | delta_ci95_hi | accuracy | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | FP32 ResNet18 baseline | baseline | y | 0.725 | 0.665 | 0.781 | – | – | – | 0.726 | 0.718 | 0.733 |
| int8_ptq | INT8 PTQ | baseline | y | 0.728 | 0.670 | 0.781 | 0.002 | -0.005 | 0.009 | 0.728 | 0.725 | 0.731 |
| prune0_int8 | Fine-tune only -> INT8 (control, no pruning) | sequential | y | 0.730 | 0.674 | 0.784 | 0.005 | -0.027 | 0.032 | 0.730 | 0.709 | 0.751 |
| prune30_int8 | Prune 30% -> INT8 | sequential | y | 0.702 | 0.653 | 0.753 | -0.023 | -0.059 | 0.014 | 0.706 | 0.606 | 0.802 |
| prune50_int8 | Prune 50% -> INT8 | sequential | y | 0.699 | 0.657 | 0.741 | -0.026 | -0.054 | 0.004 | 0.700 | 0.688 | 0.711 |
| prune70_int8 | Prune 70% -> INT8 | sequential | y | 0.715 | 0.621 | 0.798 | -0.010 | -0.060 | 0.035 | 0.716 | 0.789 | 0.645 |
| geta_mixed | GETA-mixed (4-8 bit) | joint-geta | n | 0.674 | 0.624 | 0.726 | -0.052 | -0.097 | -0.010 | 0.675 | 0.615 | 0.734 |
| geta_mixed_as_int8 | GETA-mixed forced into INT8 | joint-geta | y | 0.669 | 0.617 | 0.717 | -0.056 | -0.098 | -0.021 | 0.673 | 0.800 | 0.551 |
| geta_int8 | GETA-INT8 | joint-geta | y | 0.703 | 0.642 | 0.759 | -0.022 | -0.064 | 0.018 | 0.703 | 0.710 | 0.697 |
| hybrid_prune_qat | Hybrid (prune+QAT) | joint-hybrid | y | 0.730 | 0.675 | 0.788 | 0.005 | -0.030 | 0.039 | 0.733 | 0.651 | 0.812 |

### 6.2 Size and compute

`flash_kb_est` and `ram_kb_est` are estimates from the model file, and the two `fits_*` columns are derived from them. No board measurements exist yet: every measured-latency, measured-memory and energy column in the source file is empty.

| key | size_kb | size_mb | size_basis | params_nonzero | params_total | size_kb_sparse_theoretical | flops_millions | bops_millions | flash_kb_est | ram_kb_est | fits_stm32n6 | fits_pico2 | host_latency_ms_onnxruntime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 43,632.1 | 44.68 | ONNX file | 11,166,466 | 11,166,466 | 43,619 | 707.9 | 707.9 | 43,619 | 1,584 | yes | no | 13.62 |
| int8_ptq | 11,024.7 | 11.29 | ONNX file | 10,941,223 | 11,166,466 | 10,684.8 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.50 |
| prune0_int8 | 11,024.7 | 11.29 | ONNX file | 10,946,981 | 11,166,466 | 10,690.4 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.58 |
| prune30_int8 | 5,423.9 | 5.554 | ONNX file | 5,348,889 | 5,454,612 | 5,223.5 | 345.1 | 21.57 | 5,379.3 | 272.2 | yes | no | 7.028 |
| prune50_int8 | 2,810.7 | 2.878 | ONNX file | 2,740,763 | 2,793,858 | 2,676.5 | 180.9 | 11.31 | 2,766.1 | 198.0 | yes | yes | 3.878 |
| prune70_int8 | 1,038.8 | 1.064 | ONNX file | 976,316 | 995,028 | 953.4 | 65.88 | 4.118 | 994.2 | 117.6 | yes | yes | 2.248 |
| geta_mixed | 1,004.3 | 1.028 | theoretical params x bits / 8 | 1,362,098 | 1,716,091 | 819.7 | 402.5 | 17.74 | – | – | – | – | – |
| geta_mixed_as_int8 | 1,790.7 | 1.834 | ONNX file | 1,362,090 | 1,716,091 | 1,330.2 | 402.5 | 25.16 | 1,724.4 | 396.0 | yes | yes | 3.556 |
| geta_int8 | 2,143.9 | 2.195 | ONNX file | 1,987,575 | 2,078,213 | 1,941.0 | 385.8 | 24.11 | 2,077.6 | 396.0 | yes | yes | 3.600 |
| hybrid_prune_qat | 11,024.6 | 11.29 | ONNX file | 4,469,460 | 11,166,466 | 4,364.7 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.66 |

### 6.3 Notes per configuration

| key | notes |
|---|---|
| int8_ptq | every weight-bearing layer is INT8 |
| prune0_int8 | control: same fine-tuning recipe as the pruned models, nothing removed; isolates the effect of the extra fine-tuning |
| geta_mixed | NOT deployable as-is: per-layer sub-8-bit weights from a learned non-linear quantizer; accuracy from GETA fake-quant simulation; size theoretical (params x bits / 8) |
| geta_mixed_as_int8 | what you would flash: sub-8-bit size advantage is lost |
| geta_int8 | GETA's construct_subnet() output does not run; zeroed channels sliced with torch-pruning; learned input clips kept as ONNX Clip |
| hybrid_prune_qat | unstructured sparsity: dense kernels still execute/store every zero; only *_sparse_theoretical shrinks |

### 6.4 Pairwise comparisons

Macro-F1 of `a` minus macro-F1 of `b` on the same test chunks, with a paired patient-bootstrap interval. `prediction_agreement` is the share of chunks where the two models give the same answer.

| a | b | macro_f1_a_minus_b | ci95_lo | ci95_hi | ci_excludes_zero | prediction_agreement |
|---|---|---|---|---|---|---|
| int8_ptq | fp32_baseline | 0.002 | -0.005 | 0.009 | no | 0.967 |
| prune0_int8 | int8_ptq | 0.002 | -0.027 | 0.028 | no | 0.840 |
| prune30_int8 | prune0_int8 | -0.028 | -0.063 | 0.008 | no | 0.778 |
| prune50_int8 | prune0_int8 | -0.031 | -0.054 | -0.007 | yes | 0.756 |
| prune70_int8 | prune0_int8 | -0.015 | -0.070 | 0.034 | no | 0.767 |
| geta_int8 | prune70_int8 | -0.012 | -0.056 | 0.037 | no | 0.753 |
| geta_int8 | prune50_int8 | 0.004 | -0.032 | 0.033 | no | 0.739 |
| geta_int8 | prune30_int8 | 0.001 | -0.038 | 0.032 | no | 0.735 |
| geta_int8 | prune0_int8 | -0.027 | -0.066 | 0.004 | no | 0.762 |
| geta_int8 | int8_ptq | -0.024 | -0.062 | 0.011 | no | 0.773 |
| hybrid_prune_qat | prune50_int8 | 0.031 | 0.003 | 0.061 | yes | 0.746 |
| hybrid_prune_qat | prune0_int8 | 0.000 | -0.024 | 0.026 | no | 0.822 |
| hybrid_prune_qat | int8_ptq | 0.003 | -0.028 | 0.035 | no | 0.817 |
| geta_int8 | geta_int8_sim | -0.002 | -0.011 | 0.008 | no | 0.957 |
| geta_mixed | geta_int8 | -0.030 | -0.070 | 0.016 | no | 0.769 |
| geta_mixed_as_int8 | geta_mixed | -0.005 | -0.044 | 0.029 | no | 0.740 |
| fp32_baseline | fp32_torch_gpu | 0.000 | 0.000 | 0.000 | no | 1.000 |

## 7. Distilled vs plain ResNet18 under each compression method

Same test chunks for both models. `macro_f1_diff` is distilled minus plain, with a paired patient-bootstrap interval. Each compressed model is a single run. Source: `results/robustness/distilled_vs_plain.csv`.

### 7.1 ALL (2,623 chunks, 76 patients)

| config | distilled_size_mb | plain_size_mb | distilled_macro_f1 | plain_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | ci_excludes_zero | distilled_auroc | plain_auroc |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 44.68 | 44.68 | 0.746 | 0.725 | 0.020 | -0.016 | 0.056 | no | 0.812 | 0.801 |
| int8_ptq | 11.29 | 11.29 | 0.744 | 0.728 | 0.017 | -0.018 | 0.049 | no | 0.814 | 0.800 |
| prune0_int8 | 11.29 | 11.29 | 0.724 | 0.730 | -0.007 | -0.040 | 0.021 | no | 0.803 | 0.800 |
| prune30_int8 | 5.554 | 5.554 | 0.742 | 0.702 | 0.040 | 0.006 | 0.069 | yes | 0.832 | 0.779 |
| prune50_int8 | 2.878 | 2.878 | 0.705 | 0.699 | 0.006 | -0.026 | 0.036 | no | 0.786 | 0.772 |
| prune70_int8 | 1.064 | 1.064 | 0.678 | 0.715 | -0.037 | -0.072 | 0.002 | no | 0.755 | 0.780 |
| hybrid_prune_qat | 11.29 | 11.29 | 0.728 | 0.730 | -0.003 | -0.037 | 0.033 | no | 0.807 | 0.818 |
| geta_int8 | 2.187 | 2.195 | 0.735 | 0.703 | 0.031 | -0.007 | 0.066 | no | 0.821 | 0.786 |
| geta_mixed | 0.990 | 1.028 | 0.722 | 0.674 | 0.049 | 0.012 | 0.079 | yes | 0.812 | 0.755 |
| geta_mixed_as_int8 | 1.789 | 1.834 | 0.694 | 0.669 | 0.025 | -0.006 | 0.057 | no | 0.774 | 0.760 |

### 7.2 ICBHIprocessed (1,367 chunks, 27 patients)

| config | distilled_size_mb | plain_size_mb | distilled_macro_f1 | plain_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | ci_excludes_zero | distilled_auroc | plain_auroc |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 44.68 | 44.68 | 0.631 | 0.572 | 0.058 | 0.000 | 0.114 | yes | 0.656 | 0.632 |
| int8_ptq | 11.29 | 11.29 | 0.629 | 0.583 | 0.046 | -0.011 | 0.103 | no | 0.659 | 0.631 |
| prune0_int8 | 11.29 | 11.29 | 0.579 | 0.592 | -0.013 | -0.079 | 0.042 | no | 0.620 | 0.626 |
| prune30_int8 | 5.554 | 5.554 | 0.648 | 0.591 | 0.056 | 0.003 | 0.099 | yes | 0.696 | 0.637 |
| prune50_int8 | 2.878 | 2.878 | 0.564 | 0.594 | -0.031 | -0.070 | 0.016 | no | 0.619 | 0.629 |
| prune70_int8 | 1.064 | 1.064 | 0.517 | 0.498 | 0.019 | -0.029 | 0.065 | no | 0.539 | 0.571 |
| hybrid_prune_qat | 11.29 | 11.29 | 0.602 | 0.634 | -0.031 | -0.086 | 0.014 | no | 0.642 | 0.702 |
| geta_int8 | 2.187 | 2.195 | 0.592 | 0.595 | -0.003 | -0.057 | 0.069 | no | 0.682 | 0.658 |
| geta_mixed | 0.990 | 1.028 | 0.608 | 0.543 | 0.065 | 0.012 | 0.113 | yes | 0.666 | 0.574 |
| geta_mixed_as_int8 | 1.789 | 1.834 | 0.552 | 0.564 | -0.012 | -0.080 | 0.056 | no | 0.578 | 0.613 |

### 7.3 KAUHprocessed (180 chunks, 10 patients)

| config | distilled_size_mb | plain_size_mb | distilled_macro_f1 | plain_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | ci_excludes_zero | distilled_auroc | plain_auroc |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 44.68 | 44.68 | 0.793 | 0.727 | 0.067 | -0.011 | 0.158 | no | 0.932 | 0.841 |
| int8_ptq | 11.29 | 11.29 | 0.766 | 0.711 | 0.056 | -0.021 | 0.141 | no | 0.926 | 0.834 |
| prune0_int8 | 11.29 | 11.29 | 0.820 | 0.792 | 0.028 | -0.031 | 0.079 | no | 0.937 | 0.862 |
| prune30_int8 | 5.554 | 5.554 | 0.726 | 0.798 | -0.072 | -0.169 | 0.031 | no | 0.878 | 0.885 |
| prune50_int8 | 2.878 | 2.878 | 0.750 | 0.689 | 0.061 | -0.074 | 0.191 | no | 0.835 | 0.851 |
| prune70_int8 | 1.064 | 1.064 | 0.603 | 0.658 | -0.055 | -0.148 | 0.060 | no | 0.771 | 0.810 |
| hybrid_prune_qat | 11.29 | 11.29 | 0.827 | 0.653 | 0.174 | 0.012 | 0.240 | yes | 0.882 | 0.828 |
| geta_int8 | 2.187 | 2.195 | 0.773 | 0.683 | 0.090 | -0.099 | 0.265 | no | 0.915 | 0.744 |
| geta_mixed | 0.990 | 1.028 | 0.732 | 0.761 | -0.030 | -0.118 | 0.055 | no | 0.891 | 0.867 |
| geta_mixed_as_int8 | 1.789 | 1.834 | 0.686 | 0.641 | 0.045 | -0.032 | 0.107 | no | 0.827 | 0.827 |

### 7.4 SPRSoundprocessed (1,076 chunks, 39 patients)

| config | distilled_size_mb | plain_size_mb | distilled_macro_f1 | plain_macro_f1 | macro_f1_diff | macro_f1_diff_ci95_lo | macro_f1_diff_ci95_hi | ci_excludes_zero | distilled_auroc | plain_auroc |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 44.68 | 44.68 | 0.794 | 0.801 | -0.007 | -0.062 | 0.041 | no | 0.886 | 0.867 |
| int8_ptq | 11.29 | 11.29 | 0.791 | 0.796 | -0.006 | -0.061 | 0.042 | no | 0.885 | 0.864 |
| prune0_int8 | 11.29 | 11.29 | 0.782 | 0.779 | 0.003 | -0.025 | 0.048 | no | 0.867 | 0.873 |
| prune30_int8 | 5.554 | 5.554 | 0.747 | 0.733 | 0.015 | -0.032 | 0.063 | no | 0.869 | 0.800 |
| prune50_int8 | 2.878 | 2.878 | 0.752 | 0.721 | 0.031 | -0.015 | 0.085 | no | 0.843 | 0.808 |
| prune70_int8 | 1.064 | 1.064 | 0.742 | 0.734 | 0.008 | -0.067 | 0.052 | no | 0.832 | 0.822 |
| hybrid_prune_qat | 11.29 | 11.29 | 0.793 | 0.750 | 0.043 | -0.027 | 0.099 | no | 0.879 | 0.831 |
| geta_int8 | 2.187 | 2.195 | 0.764 | 0.718 | 0.046 | -0.007 | 0.093 | no | 0.854 | 0.814 |
| geta_mixed | 0.990 | 1.028 | 0.757 | 0.741 | 0.016 | -0.014 | 0.044 | no | 0.859 | 0.832 |
| geta_mixed_as_int8 | 1.789 | 1.834 | 0.732 | 0.695 | 0.037 | -0.001 | 0.074 | no | 0.858 | 0.856 |

## 8. Every compressed model by source dataset

Source: `results/robustness/compression_by_dataset.csv`. `geta_mixed` is scored in GETA's own simulation and is not a deployable file; `geta_mixed_as_int8` is the deployable version of the same network.

### 8.1 Distilled ResNet18

| config | size_mb | subset | n | patients | positive_rate | majority_class_accuracy | accuracy | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 44.68 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.746 | 0.746 | 0.692 | 0.797 | 0.812 | 0.760 | 0.731 |
| fp32_baseline | 44.68 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.660 | 0.631 | 0.567 | 0.677 | 0.656 | 0.737 | 0.523 |
| fp32_baseline | 44.68 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.861 | 0.793 | 0.487 | 0.902 | 0.932 | 0.915 | 0.667 |
| fp32_baseline | 44.68 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.836 | 0.794 | 0.708 | 0.845 | 0.886 | 0.755 | 0.864 |
| int8_ptq | 11.29 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.745 | 0.744 | 0.686 | 0.798 | 0.814 | 0.775 | 0.715 |
| int8_ptq | 11.29 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.663 | 0.629 | 0.562 | 0.676 | 0.659 | 0.758 | 0.497 |
| int8_ptq | 11.29 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.844 | 0.766 | 0.487 | 0.886 | 0.926 | 0.908 | 0.615 |
| int8_ptq | 11.29 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.831 | 0.791 | 0.701 | 0.843 | 0.885 | 0.762 | 0.855 |
| prune0_int8 | 11.29 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.724 | 0.724 | 0.668 | 0.778 | 0.803 | 0.718 | 0.729 |
| prune0_int8 | 11.29 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.614 | 0.579 | 0.520 | 0.622 | 0.620 | 0.706 | 0.451 |
| prune0_int8 | 11.29 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.878 | 0.820 | 0.487 | 0.918 | 0.937 | 0.922 | 0.718 |
| prune0_int8 | 11.29 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.837 | 0.782 | 0.727 | 0.838 | 0.867 | 0.650 | 0.902 |
| prune30_int8 | 5.554 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.744 | 0.742 | 0.689 | 0.794 | 0.832 | 0.657 | 0.829 |
| prune30_int8 | 5.554 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.666 | 0.648 | 0.594 | 0.684 | 0.696 | 0.700 | 0.606 |
| prune30_int8 | 5.554 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.778 | 0.726 | 0.455 | 0.852 | 0.878 | 0.773 | 0.795 |
| prune30_int8 | 5.554 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.838 | 0.747 | 0.700 | 0.792 | 0.869 | 0.462 | 0.969 |
| prune50_int8 | 2.878 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.705 | 0.705 | 0.641 | 0.765 | 0.786 | 0.726 | 0.686 |
| prune50_int8 | 2.878 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.609 | 0.564 | 0.505 | 0.617 | 0.619 | 0.732 | 0.394 |
| prune50_int8 | 2.878 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.817 | 0.750 | 0.473 | 0.876 | 0.835 | 0.851 | 0.692 |
| prune50_int8 | 2.878 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.809 | 0.752 | 0.690 | 0.797 | 0.843 | 0.643 | 0.866 |
| prune70_int8 | 1.064 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.679 | 0.678 | 0.606 | 0.744 | 0.755 | 0.717 | 0.641 |
| prune70_int8 | 1.064 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.579 | 0.517 | 0.457 | 0.577 | 0.539 | 0.733 | 0.307 |
| prune70_int8 | 1.064 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.711 | 0.603 | 0.435 | 0.741 | 0.771 | 0.787 | 0.436 |
| prune70_int8 | 1.064 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.800 | 0.742 | 0.650 | 0.789 | 0.832 | 0.632 | 0.859 |
| hybrid_prune_qat | 11.29 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.728 | 0.728 | 0.682 | 0.773 | 0.807 | 0.700 | 0.755 |
| hybrid_prune_qat | 11.29 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.621 | 0.602 | 0.548 | 0.639 | 0.642 | 0.657 | 0.558 |
| hybrid_prune_qat | 11.29 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.883 | 0.827 | 0.488 | 0.906 | 0.882 | 0.929 | 0.718 |
| hybrid_prune_qat | 11.29 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.838 | 0.793 | 0.718 | 0.839 | 0.879 | 0.718 | 0.880 |
| geta_int8 | 2.187 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.735 | 0.735 | 0.659 | 0.805 | 0.821 | 0.781 | 0.691 |
| geta_int8 | 2.187 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.657 | 0.592 | 0.508 | 0.666 | 0.682 | 0.827 | 0.358 |
| geta_int8 | 2.187 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.811 | 0.773 | 0.458 | 0.914 | 0.915 | 0.780 | 0.923 |
| geta_int8 | 2.187 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.822 | 0.764 | 0.695 | 0.806 | 0.854 | 0.635 | 0.886 |
| geta_mixed | 0.990 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.722 | 0.722 | 0.668 | 0.773 | 0.812 | 0.759 | 0.687 |
| geta_mixed | 0.990 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.647 | 0.608 | 0.553 | 0.646 | 0.666 | 0.756 | 0.457 |
| geta_mixed | 0.990 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.811 | 0.732 | 0.474 | 0.805 | 0.891 | 0.865 | 0.615 |
| geta_mixed | 0.990 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.803 | 0.757 | 0.669 | 0.804 | 0.859 | 0.715 | 0.834 |
| geta_mixed_as_int8 | 1.789 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.698 | 0.694 | 0.636 | 0.744 | 0.774 | 0.824 | 0.576 |
| geta_mixed_as_int8 | 1.789 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.627 | 0.552 | 0.481 | 0.601 | 0.578 | 0.812 | 0.301 |
| geta_mixed_as_int8 | 1.789 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.828 | 0.686 | 0.493 | 0.756 | 0.827 | 0.957 | 0.359 |
| geta_mixed_as_int8 | 1.789 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.767 | 0.732 | 0.629 | 0.789 | 0.858 | 0.794 | 0.757 |

### 8.2 Plain ResNet18

| config | size_mb | subset | n | patients | positive_rate | majority_class_accuracy | accuracy | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 44.68 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.726 | 0.725 | 0.665 | 0.781 | 0.801 | 0.718 | 0.733 |
| fp32_baseline | 44.68 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.612 | 0.572 | 0.520 | 0.616 | 0.632 | 0.717 | 0.426 |
| fp32_baseline | 44.68 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.811 | 0.727 | 0.478 | 0.846 | 0.841 | 0.872 | 0.590 |
| fp32_baseline | 44.68 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.856 | 0.801 | 0.736 | 0.832 | 0.867 | 0.643 | 0.930 |
| int8_ptq | 11.29 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.728 | 0.728 | 0.670 | 0.781 | 0.800 | 0.725 | 0.731 |
| int8_ptq | 11.29 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.621 | 0.583 | 0.529 | 0.620 | 0.631 | 0.724 | 0.440 |
| int8_ptq | 11.29 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.806 | 0.711 | 0.477 | 0.833 | 0.834 | 0.879 | 0.538 |
| int8_ptq | 11.29 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.850 | 0.796 | 0.729 | 0.827 | 0.864 | 0.650 | 0.920 |
| prune0_int8 | 11.29 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.730 | 0.730 | 0.674 | 0.784 | 0.800 | 0.709 | 0.751 |
| prune0_int8 | 11.29 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.624 | 0.592 | 0.538 | 0.639 | 0.626 | 0.710 | 0.473 |
| prune0_int8 | 11.29 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.867 | 0.792 | 0.492 | 0.894 | 0.862 | 0.936 | 0.615 |
| prune0_int8 | 11.29 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.843 | 0.779 | 0.725 | 0.805 | 0.873 | 0.592 | 0.930 |
| prune30_int8 | 5.554 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.706 | 0.702 | 0.653 | 0.753 | 0.779 | 0.606 | 0.802 |
| prune30_int8 | 5.554 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.601 | 0.591 | 0.544 | 0.634 | 0.637 | 0.595 | 0.612 |
| prune30_int8 | 5.554 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.850 | 0.798 | 0.475 | 0.923 | 0.885 | 0.865 | 0.795 |
| prune30_int8 | 5.554 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.814 | 0.733 | 0.684 | 0.773 | 0.800 | 0.509 | 0.920 |
| prune50_int8 | 2.878 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.700 | 0.699 | 0.657 | 0.741 | 0.772 | 0.688 | 0.711 |
| prune50_int8 | 2.878 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.621 | 0.594 | 0.564 | 0.615 | 0.629 | 0.688 | 0.503 |
| prune50_int8 | 2.878 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.789 | 0.689 | 0.471 | 0.802 | 0.851 | 0.865 | 0.513 |
| prune50_int8 | 2.878 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.784 | 0.721 | 0.640 | 0.759 | 0.808 | 0.596 | 0.850 |
| prune70_int8 | 1.064 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.716 | 0.715 | 0.621 | 0.798 | 0.780 | 0.789 | 0.645 |
| prune70_int8 | 1.064 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.625 | 0.498 | 0.412 | 0.578 | 0.571 | 0.883 | 0.170 |
| prune70_int8 | 1.064 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.761 | 0.658 | 0.468 | 0.729 | 0.810 | 0.837 | 0.487 |
| prune70_int8 | 1.064 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.824 | 0.734 | 0.673 | 0.792 | 0.822 | 0.469 | 0.947 |
| hybrid_prune_qat | 11.29 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.733 | 0.730 | 0.675 | 0.788 | 0.818 | 0.651 | 0.812 |
| hybrid_prune_qat | 11.29 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.647 | 0.634 | 0.584 | 0.679 | 0.702 | 0.655 | 0.632 |
| hybrid_prune_qat | 11.29 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.794 | 0.653 | 0.480 | 0.750 | 0.828 | 0.915 | 0.359 |
| hybrid_prune_qat | 11.29 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.832 | 0.750 | 0.692 | 0.810 | 0.831 | 0.505 | 0.945 |
| geta_int8 | 2.195 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.703 | 0.703 | 0.642 | 0.759 | 0.786 | 0.710 | 0.697 |
| geta_int8 | 2.195 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.630 | 0.595 | 0.535 | 0.637 | 0.658 | 0.722 | 0.467 |
| geta_int8 | 2.195 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.789 | 0.683 | 0.474 | 0.764 | 0.744 | 0.872 | 0.487 |
| geta_int8 | 2.195 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.783 | 0.718 | 0.641 | 0.778 | 0.814 | 0.588 | 0.850 |
| geta_mixed | 1.028 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.675 | 0.674 | 0.624 | 0.726 | 0.755 | 0.615 | 0.734 |
| geta_mixed | 1.028 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.557 | 0.543 | 0.483 | 0.582 | 0.574 | 0.570 | 0.533 |
| geta_mixed | 1.028 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.828 | 0.761 | 0.477 | 0.867 | 0.867 | 0.865 | 0.692 |
| geta_mixed | 1.028 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.800 | 0.741 | 0.653 | 0.795 | 0.832 | 0.628 | 0.860 |
| geta_mixed_as_int8 | 1.834 | ALL | 2,623 | 76 | 0.492 | 0.508 | 0.673 | 0.669 | 0.617 | 0.717 | 0.760 | 0.800 | 0.551 |
| geta_mixed_as_int8 | 1.834 | ICBHIprocessed | 1,367 | 27 | 0.638 | 0.638 | 0.618 | 0.564 | 0.513 | 0.599 | 0.613 | 0.761 | 0.366 |
| geta_mixed_as_int8 | 1.834 | KAUHprocessed | 180 | 10 | 0.783 | 0.783 | 0.811 | 0.641 | 0.487 | 0.763 | 0.827 | 0.957 | 0.282 |
| geta_mixed_as_int8 | 1.834 | SPRSoundprocessed | 1,076 | 39 | 0.257 | 0.743 | 0.720 | 0.695 | 0.603 | 0.742 | 0.856 | 0.841 | 0.678 |

## 9. Earlier benchmark: ResNet18 trained on ICBHI only

Starting model: `resnet_icbhi`. Test set: 871 chunks from 19 ICBHI patients, so these rows are not comparable with sections 5 to 8. The `lean_*` rows are copied from the LEAN benchmark for scale. Source: `results/compression_resnet/summary.csv` and `pairwise_comparisons.csv`.

### 9.1 Accuracy

`delta_macro_f1_vs_fp32` and its interval are a paired patient bootstrap against the FP32 baseline row.

| key | method | family | deployable | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | delta_macro_f1_vs_fp32 | delta_ci95_lo | delta_ci95_hi | accuracy | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | FP32 ResNet18 baseline | baseline | y | 0.645 | 0.547 | 0.735 | – | – | – | 0.661 | 0.791 | 0.500 |
| int8_ptq | INT8 PTQ | baseline | y | 0.642 | 0.551 | 0.726 | -0.002 | -0.018 | 0.011 | 0.658 | 0.781 | 0.505 |
| prune0_int8 | Fine-tune only -> INT8 (control, no pruning) | sequential | y | 0.628 | 0.518 | 0.711 | -0.017 | -0.092 | 0.044 | 0.644 | 0.770 | 0.487 |
| prune30_int8 | Prune 30% -> INT8 | sequential | y | 0.605 | 0.501 | 0.687 | -0.040 | -0.079 | -0.011 | 0.627 | 0.778 | 0.438 |
| prune50_int8 | Prune 50% -> INT8 | sequential | y | 0.589 | 0.533 | 0.645 | -0.055 | -0.117 | 0.002 | 0.595 | 0.640 | 0.539 |
| prune70_int8 | Prune 70% -> INT8 | sequential | y | 0.611 | 0.488 | 0.712 | -0.034 | -0.092 | 0.009 | 0.639 | 0.822 | 0.412 |
| geta_mixed | GETA-mixed (4-8 bit) | joint-geta | n | 0.650 | 0.566 | 0.730 | 0.005 | -0.059 | 0.052 | 0.666 | 0.795 | 0.505 |
| geta_mixed_as_int8 | GETA-mixed forced into INT8 | joint-geta | y | 0.473 | 0.385 | 0.561 | -0.171 | -0.239 | -0.108 | 0.592 | 0.963 | 0.131 |
| geta_int8 | GETA-INT8 | joint-geta | y | 0.562 | 0.477 | 0.601 | -0.083 | -0.191 | -0.013 | 0.588 | 0.749 | 0.387 |
| hybrid_prune_qat | Hybrid (prune+QAT) | joint-hybrid | y | 0.646 | 0.560 | 0.722 | 0.001 | -0.057 | 0.041 | 0.660 | 0.776 | 0.515 |
| lean_fp32_baseline | LEAN FP32 [ref] | reference | ref | 0.539 | 0.391 | 0.653 | – | – | – | 0.579 | 0.787 | 0.320 |
| lean_int8_ptq | LEAN INT8 PTQ [ref] | reference | ref | 0.553 | 0.406 | 0.663 | – | – | – | 0.589 | 0.787 | 0.343 |
| lean_prune70_int8 | LEAN prune 70% INT8 [ref] | reference | ref | 0.571 | 0.441 | 0.662 | – | – | – | 0.587 | 0.702 | 0.443 |

### 9.2 Size and compute

`flash_kb_est` and `ram_kb_est` are estimates from the model file, and the two `fits_*` columns are derived from them. No board measurements exist yet: every measured-latency, measured-memory and energy column in the source file is empty.

| key | size_kb | size_mb | size_basis | params_nonzero | params_total | size_kb_sparse_theoretical | flops_millions | bops_millions | flash_kb_est | ram_kb_est | fits_stm32n6 | fits_pico2 | host_latency_ms_onnxruntime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 43,632.1 | 44.68 | ONNX file | 11,166,466 | 11,166,466 | 43,619 | 707.9 | 707.9 | 43,619 | 1,584 | yes | no | 13.45 |
| int8_ptq | 11,024.7 | 11.29 | ONNX file | 10,939,734 | 11,166,466 | 10,683.3 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.55 |
| prune0_int8 | 11,024.7 | 11.29 | ONNX file | 10,941,762 | 11,166,466 | 10,685.3 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 12.59 |
| prune30_int8 | 5,423.9 | 5.554 | ONNX file | 5,346,369 | 5,454,612 | 5,221.1 | 345.1 | 21.57 | 5,379.3 | 272.2 | yes | no | 6.931 |
| prune50_int8 | 2,810.7 | 2.878 | ONNX file | 2,740,378 | 2,793,858 | 2,676.2 | 180.9 | 11.31 | 2,766.1 | 198.0 | yes | yes | 3.852 |
| prune70_int8 | 1,038.8 | 1.064 | ONNX file | 976,376 | 995,028 | 953.5 | 65.88 | 4.118 | 994.2 | 117.6 | yes | yes | 2.311 |
| geta_mixed | 1,055.3 | 1.081 | theoretical params x bits / 8 | 1,378,519 | 1,787,492 | 839.6 | 400.5 | 21.10 | – | – | – | – | – |
| geta_mixed_as_int8 | 1,860.0 | 1.905 | ONNX file | 1,378,511 | 1,787,492 | 1,346.2 | 400.5 | 25.03 | 1,793.7 | 396.0 | yes | yes | 3.688 |
| geta_int8 | 1,898.5 | 1.944 | ONNX file | 1,740,949 | 1,825,905 | 1,700.2 | 380.1 | 23.75 | 1,832.1 | 396.0 | yes | yes | 3.531 |
| hybrid_prune_qat | 11,024.7 | 11.29 | ONNX file | 4,469,460 | 11,166,466 | 4,364.7 | 707.9 | 44.24 | 10,979.9 | 396.0 | yes | no | 13.01 |
| lean_fp32_baseline | 590.5 | 0.605 | ONNX file | 148,770 | 148,770 | – | 50.39 | 50.39 | 581.3 | 1,568.2 | yes | no | – |
| lean_int8_ptq | 198.8 | 0.204 | ONNX file | 147,825 | 148,770 | – | 50.39 | 47.55 | 174.0 | 410.6 | yes | yes | – |
| lean_prune70_int8 | 42.49 | 0.044 | ONNX file | 13,998 | 14,126 | – | 6.917 | 6.057 | 17.77 | 410.6 | yes | yes | – |

### 9.3 Notes per configuration

| key | notes |
|---|---|
| fp32_baseline | FP32 ONNX, scored on CPU: differs from the GPU-scored test_metrics.json by one borderline chunk |
| int8_ptq | every weight-bearing layer is INT8 |
| prune0_int8 | control: same fine-tuning recipe as the pruned models, nothing removed; isolates the effect of the extra fine-tuning |
| geta_mixed | NOT deployable as-is: per-layer sub-8-bit weights from a learned non-linear quantizer; accuracy from GETA fake-quant simulation; size theoretical (params x bits / 8) |
| geta_mixed_as_int8 | what you would flash: sub-8-bit size advantage is lost |
| geta_int8 | GETA's construct_subnet() output does not run; zeroed channels sliced with torch-pruning; learned input clips kept as ONNX Clip |
| hybrid_prune_qat | unstructured sparsity: dense kernels still execute/store every zero; only *_sparse_theoretical shrinks |
| lean_fp32_baseline | LEAN row copied from results/compression/summary.csv |
| lean_int8_ptq | LEAN row copied from results/compression/summary.csv |
| lean_prune70_int8 | LEAN row copied from results/compression/summary.csv |

### 9.4 Pairwise comparisons

Macro-F1 of `a` minus macro-F1 of `b` on the same test chunks, with a paired patient-bootstrap interval. `prediction_agreement` is the share of chunks where the two models give the same answer.

| a | b | macro_f1_a_minus_b | ci95_lo | ci95_hi | ci_excludes_zero | prediction_agreement |
|---|---|---|---|---|---|---|
| int8_ptq | fp32_baseline | -0.002 | -0.018 | 0.011 | no | 0.953 |
| prune0_int8 | int8_ptq | -0.015 | -0.081 | 0.038 | no | 0.796 |
| prune30_int8 | prune0_int8 | -0.023 | -0.076 | 0.037 | no | 0.774 |
| prune50_int8 | prune0_int8 | -0.038 | -0.112 | 0.052 | no | 0.661 |
| prune70_int8 | prune0_int8 | -0.017 | -0.082 | 0.053 | no | 0.738 |
| geta_int8 | prune70_int8 | -0.049 | -0.153 | 0.041 | no | 0.682 |
| geta_int8 | prune50_int8 | -0.027 | -0.112 | 0.025 | no | 0.656 |
| geta_int8 | prune30_int8 | -0.043 | -0.132 | 0.033 | no | 0.695 |
| geta_int8 | prune0_int8 | -0.066 | -0.145 | 0.001 | no | 0.726 |
| geta_int8 | int8_ptq | -0.081 | -0.183 | -0.016 | yes | 0.707 |
| hybrid_prune_qat | prune50_int8 | 0.057 | -0.004 | 0.119 | no | 0.664 |
| hybrid_prune_qat | prune0_int8 | 0.018 | -0.040 | 0.086 | no | 0.821 |
| hybrid_prune_qat | int8_ptq | 0.003 | -0.050 | 0.041 | no | 0.791 |
| geta_int8 | geta_int8_sim | -0.005 | -0.035 | 0.029 | no | 0.928 |
| geta_mixed | geta_int8 | 0.088 | 0.009 | 0.189 | yes | 0.708 |
| geta_mixed_as_int8 | geta_mixed | -0.176 | -0.237 | -0.105 | yes | 0.738 |
| fp32_baseline | fp32_torch_gpu | -0.001 | -0.004 | 0.000 | no | 0.999 |

### 9.5 `lean_vs_resnet.csv`

Same method on LEAN and on this ResNet18, each relative to its own FP32 baseline.

| key | lean_macro_f1 | lean_ci95_lo | lean_ci95_hi | lean_delta_vs_fp32 | lean_delta_ci95_lo | lean_delta_ci95_hi | lean_size_kb | lean_size_reduction_x | lean_flops_reduction_x | lean_bops_reduction_x | resnet_macro_f1 | resnet_ci95_lo | resnet_ci95_hi | resnet_delta_vs_fp32 | resnet_delta_ci95_lo | resnet_delta_ci95_hi | resnet_size_kb | resnet_size_reduction_x | resnet_flops_reduction_x | resnet_bops_reduction_x |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 0.539 | 0.391 | 0.653 | – | – | – | 590.5 | 1.000 | 1.000 | 1.000 | 0.645 | 0.547 | 0.735 | – | – | – | 43,632 | 1.000 | 1.000 | 1.000 |
| int8_ptq | 0.553 | 0.406 | 0.663 | 0.014 | 0.006 | 0.021 | 198.8 | 2.970 | 1.000 | 1.060 | 0.642 | 0.551 | 0.726 | -0.002 | -0.018 | 0.011 | 11,025 | 3.958 | 1.000 | 16.00 |
| prune0_int8 | 0.566 | 0.434 | 0.656 | 0.027 | -0.041 | 0.098 | 198.8 | 2.970 | 1.000 | 1.060 | 0.628 | 0.518 | 0.711 | -0.017 | -0.092 | 0.044 | 11,025 | 3.958 | 1.000 | 16.00 |
| prune30_int8 | 0.566 | 0.438 | 0.660 | 0.027 | -0.032 | 0.093 | 109.9 | 5.374 | 1.952 | 2.110 | 0.605 | 0.501 | 0.687 | -0.040 | -0.079 | -0.011 | 5,423.9 | 8.044 | 2.052 | 32.83 |
| prune50_int8 | 0.568 | 0.437 | 0.669 | 0.030 | -0.012 | 0.081 | 69.88 | 8.449 | 3.377 | 3.724 | 0.589 | 0.533 | 0.645 | -0.055 | -0.117 | 0.002 | 2,810.7 | 15.52 | 3.912 | 62.60 |
| prune70_int8 | 0.571 | 0.441 | 0.662 | 0.032 | -0.026 | 0.090 | 42.49 | 13.90 | 7.285 | 8.319 | 0.611 | 0.488 | 0.712 | -0.034 | -0.092 | 0.009 | 1,038.8 | 42.00 | 10.74 | 171.9 |
| geta_mixed | 0.572 | 0.442 | 0.667 | 0.033 | -0.032 | 0.103 | 64.98 | 9.087 | 1.002 | 1.061 | 0.650 | 0.566 | 0.730 | 0.005 | -0.059 | 0.052 | 1,055.3 | 41.34 | 1.767 | 33.55 |
| geta_mixed_as_int8 | 0.552 | 0.422 | 0.654 | 0.013 | -0.062 | 0.091 | 122.3 | 4.828 | 1.002 | 1.060 | 0.473 | 0.385 | 0.561 | -0.171 | -0.239 | -0.108 | 1,860 | 23.46 | 1.767 | 28.28 |
| geta_int8 | 0.593 | 0.463 | 0.686 | 0.054 | 0.002 | 0.120 | 122.3 | 4.828 | 1.002 | 1.060 | 0.562 | 0.477 | 0.601 | -0.083 | -0.191 | -0.013 | 1,898.4 | 22.98 | 1.863 | 29.80 |
| hybrid_prune_qat | 0.565 | 0.433 | 0.667 | 0.026 | -0.008 | 0.072 | 198.8 | 2.970 | 1.000 | 1.060 | 0.646 | 0.560 | 0.722 | 0.001 | -0.057 | 0.041 | 11,025 | 3.958 | 1.000 | 16.00 |

## 10. Earlier benchmark: LEAN trained on ICBHI only

Starting model: `lean_icbhi`. Same 19-patient ICBHI test set as section 9. The `*_icbhi` rows at the end are uncompressed reference models. Source: `results/compression/summary.csv` and `pairwise_comparisons.csv`.

### 10.1 Accuracy

`delta_macro_f1_vs_fp32` and its interval are a paired patient bootstrap against the FP32 baseline row.

| key | method | family | deployable | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | delta_macro_f1_vs_fp32 | delta_ci95_lo | delta_ci95_hi | accuracy | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | FP32 lean baseline | baseline | y | 0.539 | 0.391 | 0.653 | – | – | – | 0.579 | 0.787 | 0.320 |
| int8_ptq | INT8 PTQ | baseline | y | 0.553 | 0.406 | 0.663 | 0.014 | 0.006 | 0.021 | 0.589 | 0.787 | 0.343 |
| prune0_int8 | Fine-tune only -> INT8 (control, no pruning) | sequential | y | 0.566 | 0.434 | 0.656 | 0.027 | -0.041 | 0.098 | 0.576 | 0.660 | 0.472 |
| prune30_int8 | Prune 30% -> INT8 | sequential | y | 0.566 | 0.438 | 0.660 | 0.027 | -0.032 | 0.093 | 0.579 | 0.677 | 0.456 |
| prune50_int8 | Prune 50% -> INT8 | sequential | y | 0.568 | 0.437 | 0.669 | 0.030 | -0.012 | 0.081 | 0.587 | 0.714 | 0.428 |
| prune70_int8 | Prune 70% -> INT8 | sequential | y | 0.571 | 0.441 | 0.662 | 0.032 | -0.026 | 0.090 | 0.587 | 0.702 | 0.443 |
| prune50_nolstm_int8 | Prune 50% -> INT8 (conv+fc1 only, GETA-matched control) | sequential | y | 0.565 | 0.433 | 0.667 | 0.026 | -0.012 | 0.075 | 0.584 | 0.716 | 0.420 |
| geta_mixed | GETA-mixed (4-8 bit) | joint-geta | n | 0.572 | 0.442 | 0.667 | 0.033 | -0.032 | 0.103 | 0.583 | 0.671 | 0.474 |
| geta_mixed_as_int8 | GETA-mixed forced into INT8 | joint-geta | y | 0.552 | 0.422 | 0.654 | 0.013 | -0.062 | 0.091 | 0.559 | 0.617 | 0.487 |
| geta_int8 | GETA-INT8 | joint-geta | y | 0.593 | 0.463 | 0.686 | 0.054 | 0.002 | 0.120 | 0.610 | 0.731 | 0.459 |
| hybrid_prune_qat | Hybrid (prune+QAT) | joint-hybrid | y | 0.565 | 0.433 | 0.667 | 0.026 | -0.008 | 0.072 | 0.586 | 0.723 | 0.415 |
| hybrid_moe | Hybrid (full MoE) | joint-hybrid | n | 0.613 | 0.487 | 0.726 | 0.074 | 0.005 | 0.182 | 0.615 | 0.631 | 0.595 |
| efficientat_icbhi | EfficientAT (MobileNetV3-S) FP32 [ref] | reference | ref | 0.501 | – | – | – | – | – | 0.504 | 0.530 | 0.472 |
| resnet_icbhi | ResNet18 FP32 [ref] | reference | ref | 0.646 | – | – | – | – | – | 0.662 | 0.791 | 0.503 |
| ast_icbhi | AST FP32 [ref] | reference | ref | 0.493 | – | – | – | – | – | 0.498 | 0.354 | 0.678 |

### 10.2 Size and compute

`flash_kb_est` and `ram_kb_est` are estimates from the model file, and the two `fits_*` columns are derived from them. No board measurements exist yet: every measured-latency, measured-memory and energy column in the source file is empty.

| key | size_kb | size_mb | size_basis | params_nonzero | params_total | size_kb_sparse_theoretical | flops_millions | bops_millions | flash_kb_est | ram_kb_est | fits_stm32n6 | fits_pico2 | host_latency_ms_onnxruntime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 590.5 | 0.605 | ONNX file | 148,770 | 148,770 | 581.1 | 50.39 | 50.39 | 581.3 | 1,568.2 | yes | no | 5.315 |
| int8_ptq | 198.8 | 0.204 | ONNX file | 147,825 | 148,770 | 170.6 | 50.39 | 47.55 | 174.0 | 410.6 | yes | yes | 6.610 |
| prune0_int8 | 198.8 | 0.204 | ONNX file | 147,841 | 148,770 | 170.6 | 50.39 | 47.55 | 174.0 | 410.6 | yes | yes | 6.529 |
| prune30_int8 | 109.9 | 0.113 | ONNX file | 71,553 | 72,102 | 82.77 | 25.82 | 23.89 | 85.14 | 410.6 | yes | yes | 6.048 |
| prune50_int8 | 69.88 | 0.072 | ONNX file | 37,167 | 37,522 | 43.42 | 14.92 | 13.53 | 45.15 | 410.6 | yes | yes | 4.978 |
| prune70_int8 | 42.49 | 0.044 | ONNX file | 13,998 | 14,126 | 16.72 | 6.917 | 6.057 | 17.77 | 410.6 | yes | yes | 5.168 |
| prune50_nolstm_int8 | 97.39 | 0.100 | ONNX file | 45,742 | 46,098 | 70.92 | 48.84 | 47.45 | 72.65 | 410.6 | yes | yes | 6.897 |
| geta_mixed | 64.98 | 0.067 | theoretical params x bits / 8 | 70,209 | 70,218 | 64.97 | 50.31 | 47.48 | – | – | – | – | – |
| geta_mixed_as_int8 | 122.3 | 0.125 | ONNX file | 70,209 | 70,218 | 94.81 | 50.31 | 47.54 | 96.21 | 410.6 | yes | yes | 6.532 |
| geta_int8 | 122.3 | 0.125 | ONNX file | 69,153 | 70,218 | 93.78 | 50.31 | 47.54 | 96.21 | 410.6 | yes | yes | 6.567 |
| hybrid_prune_qat | 198.8 | 0.204 | ONNX file | 59,905 | 148,770 | 82.02 | 50.39 | 47.55 | 174.0 | 410.6 | yes | yes | 7.231 |
| hybrid_moe | 607.5 | 0.622 | ONNX file | 183,878 | 450,473 | 262.4 | 151.2 | 142.7 | 538.4 | 783.1 | yes | no | 20.06 |
| efficientat_icbhi | 5,936.1 | 6.079 | params x 4 bytes | 1,519,618 | 1,519,618 | – | 24.22 | 24.22 | 5,936.1 | 450.0 | yes | no | – |
| resnet_icbhi | 43,637.8 | 44.69 | params x 4 bytes | 11,171,266 | 11,171,266 | – | 712.0 | 712.0 | 43,637.8 | 1,584 | yes | no | – |
| ast_icbhi | 333,585 | 341.6 | params x 4 bytes | 85,397,762 | 85,397,762 | – | 15,507.5 | 15,507.5 | 333,585 | 2,730 | no | no | – |

### 10.3 Notes per configuration

| key | notes |
|---|---|
| fp32_baseline | FP32 ONNX; LSTM is 94% of FLOPs |
| int8_ptq | LSTM stays float32 (no static-quant support): file 3x smaller, BOPs -6% |
| prune0_int8 | control: same fine-tuning recipe as the pruned models, nothing removed; isolates the effect of the extra fine-tuning |
| prune50_nolstm_int8 | control: same prunable layers as GETA |
| geta_mixed | NOT deployable as-is: per-layer 4-6 bit weights from a learned non-linear quantizer; accuracy from GETA fake-quant simulation; size theoretical (params x bits / 8) |
| geta_mixed_as_int8 | what you would flash: sub-8-bit size advantage is lost |
| geta_int8 | GETA pruned fc1 units only (cannot prune/quantize LSTM); its construct_subnet() failed, groups sliced with prune.py |
| hybrid_prune_qat | unstructured sparsity: dense kernels still execute/store every zero; only *_sparse_theoretical shrinks |
| hybrid_moe | NOT deployable as-is: needs all experts + gate in flash and one full inference per expert |
| efficientat_icbhi | reference only (not compressed); metrics from results/efficientat_icbhi |
| resnet_icbhi | reference only (not compressed); metrics from results/resnet_icbhi |
| ast_icbhi | reference only (not compressed); metrics from results/ast_icbhi; FLOPs are a thop lower bound (attention matmuls not counted) |

### 10.4 Pairwise comparisons

Macro-F1 of `a` minus macro-F1 of `b` on the same test chunks, with a paired patient-bootstrap interval. `prediction_agreement` is the share of chunks where the two models give the same answer.

| a | b | macro_f1_a_minus_b | ci95_lo | ci95_hi | ci_excludes_zero | prediction_agreement |
|---|---|---|---|---|---|---|
| geta_int8 | prune50_nolstm_int8 | 0.028 | -0.001 | 0.062 | no | 0.933 |
| geta_int8 | prune50_int8 | 0.025 | -0.003 | 0.057 | no | 0.936 |
| geta_int8 | prune0_int8 | 0.028 | 0.006 | 0.052 | yes | 0.935 |
| hybrid_prune_qat | prune50_int8 | -0.003 | -0.012 | 0.007 | no | 0.985 |
| hybrid_prune_qat | int8_ptq | 0.012 | -0.020 | 0.055 | no | 0.932 |
| hybrid_prune_qat | prune0_int8 | -0.001 | -0.043 | 0.044 | no | 0.904 |
| prune70_int8 | prune0_int8 | 0.005 | -0.025 | 0.030 | no | 0.932 |
| hybrid_moe | hybrid_prune_qat | 0.047 | -0.001 | 0.131 | no | 0.862 |
| hybrid_moe | prune0_int8 | 0.047 | -0.011 | 0.136 | no | 0.855 |
| geta_mixed | geta_int8 | -0.021 | -0.042 | -0.001 | yes | 0.951 |

### 10.5 `size_table.csv`

Size table.

| model | run | test_macro_f1 | test_accuracy | params | fp32_size_mb | int8_size_mb_est | checkpoint_file_mb | peak_act_fp32_kb_est | peak_act_int8_kb_est | peak_act_layer | stm32n6_flash_fp32 | stm32n6_flash_int8 | stm32n6_ram_fp32_est | stm32n6_ram_int8_est | pico2_flash_fp32 | pico2_flash_int8 | pico2_ram_fp32_est | pico2_ram_int8_est | ram_note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lean | lean_icbhi | 0.539 | 0.579 | 148,770 | 0.568 | 0.142 | 0.571 | 1,568 | 392.0 | MaxPool2d | yes | yes | yes | yes | yes | yes | no | marginal | lower bound: largest single conv/linear/pool/LSTM layer (inputs+output), weights assumed executed in place from flash; LEAN additionally needs the 312 KB float32 waveform input buffer. If it is still allocated while the CNN runs the INT8 peak is ~704 KB, over the Pico 2's 520 KB, so pico2_ram_int8_est is MARGINAL (fits only if the runtime frees or reuses the waveform buffer before the conv layer) |
| efficientat | efficientat_icbhi | 0.500 | 0.504 | 1,519,618 | 5.797 | 1.449 | 5.925 | 450.0 | 112.5 | Conv2d | yes | yes | yes | yes | no | yes | yes | yes | lower bound: largest single conv/linear/pool/LSTM layer (inputs+output), weights assumed executed in place from flash |
| resnet | resnet_icbhi | 0.646 | 0.662 | 11,171,266 | 42.62 | 10.65 | 42.69 | 1,584 | 396.0 | MaxPool2d | yes | yes | yes | yes | no | no | no | yes | lower bound: largest single conv/linear/pool/LSTM layer (inputs+output), weights assumed executed in place from flash |
| ast | ast_icbhi | 0.493 | 0.498 | 85,397,762 | 325.8 | 81.44 | 325.8 | 2,730 | 682.5 | Linear | no | no | yes | yes | no | no | no | no | lower bound: largest single conv/linear/pool/LSTM layer (inputs+output), weights assumed executed in place from flash |

## 11. Quantization of the transformer models (RepQ)

Source: `results/compression_ast/<run>/repq_summary.csv` and the `metrics.json` in each configuration folder.

### 11.1 ast_pretrained_combined

`repq_summary.csv`:

| preset | w_bits | a_bits | macro_f1 | delta_macro_f1 | accuracy | auroc | recall | specificity | theo_size_mb | reparam_fp32_max_abs_err | latency_ms_per_clip |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 32 | 32 | 0.761 | 0.000 | 0.761 | 0.831 | 0.791 | 0.731 | 341.7 | 0.000 | 2.368 |
| repq_w8a8 | 8 | 8 | 0.758 | -0.003 | 0.758 | 0.834 | 0.776 | 0.740 | 86.19 | 0.000 | 4.583 |
| repq_w6a6 | 6 | 6 | 0.754 | -0.007 | 0.754 | 0.835 | 0.750 | 0.758 | 64.91 | 0.000 | 4.574 |
| repq_w4a4 | 4 | 4 | 0.330 | -0.431 | 0.492 | 0.561 | 1.000 | 0.000 | 43.63 | 0.000 | 4.556 |

Per-configuration `metrics.json`:

| config | loss | accuracy | precision | recall | specificity | f1 | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | tn | fp | fn | tp | latency_ms_per_clip | size_mb | preset | method | w_bits | a_bits | n_calib | reparam_fp32_max_abs_err | theoretical_size_mb | quantized_params | unquantized_params | delta_macro_f1_vs_fp32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 0.688 | 0.761 | 0.740 | 0.791 | 0.731 | 0.765 | 0.761 | 0.696 | 0.820 | 0.831 | 975 | 358 | 269 | 1,021 | 2.368 | 341.7 | – | – | – | – | – | – | – | – | – | – |
| repq_w4a4 | 0.820 | 0.492 | 0.492 | 1.000 | 0.000 | 0.659 | 0.330 | 0.270 | 0.377 | 0.561 | 0 | 1,333 | 0 | 1,290 | 4.556 | – | w4a4 | RepQ-ViT PTQ (W4A4, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 4 | 4 | 64 | 0.000 | 43.63 | 85,132,800 | 264,962 | -0.431 |
| repq_w6a6 | 0.639 | 0.754 | 0.750 | 0.750 | 0.758 | 0.750 | 0.754 | 0.692 | 0.814 | 0.835 | 1,011 | 322 | 323 | 967 | 4.574 | – | w6a6 | RepQ-ViT PTQ (W6A6, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 6 | 6 | 64 | 0.000 | 64.91 | 85,132,800 | 264,962 | -0.007 |
| repq_w8a8 | 0.676 | 0.758 | 0.743 | 0.776 | 0.740 | 0.759 | 0.758 | 0.694 | 0.817 | 0.834 | 987 | 346 | 289 | 1,001 | 4.583 | – | w8a8 | RepQ-ViT PTQ (W8A8, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 8 | 8 | 64 | 0.000 | 86.19 | 85,132,800 | 264,962 | -0.003 |

### 11.2 ssast_small_combined

`repq_summary.csv`:

| preset | w_bits | a_bits | macro_f1 | delta_macro_f1 | accuracy | auroc | recall | specificity | theo_size_mb | reparam_fp32_max_abs_err | latency_ms_per_clip |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 32 | 32 | 0.710 | 0.000 | 0.711 | 0.787 | 0.768 | 0.656 | 85.78 | 0.000 | 0.800 |
| repq_w8a8 | 8 | 8 | 0.715 | 0.004 | 0.717 | 0.791 | 0.810 | 0.626 | 21.70 | 0.000 | 1.349 |
| repq_w6a6 | 6 | 6 | 0.704 | -0.007 | 0.707 | 0.787 | 0.833 | 0.586 | 16.36 | 0.000 | 1.344 |
| repq_w4a4 | 4 | 4 | 0.552 | -0.158 | 0.559 | 0.588 | 0.443 | 0.671 | 11.03 | 0.000 | 1.342 |

Per-configuration `metrics.json`:

| config | loss | accuracy | precision | recall | specificity | f1 | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | tn | fp | fn | tp | latency_ms_per_clip | size_mb | preset | method | w_bits | a_bits | n_calib | reparam_fp32_max_abs_err | theoretical_size_mb | quantized_params | unquantized_params | delta_macro_f1_vs_fp32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 0.556 | 0.711 | 0.683 | 0.768 | 0.656 | 0.723 | 0.710 | 0.634 | 0.779 | 0.787 | 874 | 459 | 299 | 991 | 0.800 | 85.78 | – | – | – | – | – | – | – | – | – | – |
| repq_w4a4 | 0.685 | 0.559 | 0.566 | 0.443 | 0.671 | 0.497 | 0.552 | 0.475 | 0.623 | 0.588 | 895 | 438 | 719 | 571 | 1.342 | – | w4a4 | RepQ-ViT PTQ (W4A4, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 4 | 4 | 64 | 0.000 | 11.03 | 21,332,736 | 91,010 | -0.158 |
| repq_w6a6 | 0.550 | 0.707 | 0.661 | 0.833 | 0.586 | 0.737 | 0.704 | 0.616 | 0.780 | 0.787 | 781 | 552 | 216 | 1,074 | 1.344 | – | w6a6 | RepQ-ViT PTQ (W6A6, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 6 | 6 | 64 | 0.000 | 16.36 | 21,332,736 | 91,010 | -0.007 |
| repq_w8a8 | 0.545 | 0.717 | 0.677 | 0.810 | 0.626 | 0.738 | 0.715 | 0.632 | 0.789 | 0.791 | 835 | 498 | 245 | 1,045 | 1.349 | – | w8a8 | RepQ-ViT PTQ (W8A8, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 8 | 8 | 64 | 0.000 | 21.70 | 21,332,736 | 91,010 | 0.004 |

### 11.3 ssast_tiny_combined

`repq_summary.csv`:

| preset | w_bits | a_bits | macro_f1 | delta_macro_f1 | accuracy | auroc | recall | specificity | theo_size_mb | reparam_fp32_max_abs_err | latency_ms_per_clip |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | 32 | 32 | 0.680 | 0.000 | 0.684 | 0.777 | 0.582 | 0.782 | 21.70 | 0.000 | 0.717 |
| repq_w8a8 | 8 | 8 | 0.652 | -0.028 | 0.659 | 0.772 | 0.522 | 0.792 | 5.540 | 0.000 | 1.331 |
| repq_w6a6 | 6 | 6 | 0.675 | -0.005 | 0.677 | 0.770 | 0.606 | 0.746 | 4.200 | 0.000 | 1.329 |
| repq_w4a4 | 4 | 4 | 0.375 | -0.305 | 0.477 | 0.454 | 0.894 | 0.073 | 2.861 | 0.000 | 1.340 |

Per-configuration `metrics.json`:

| config | loss | accuracy | precision | recall | specificity | f1 | macro_f1 | macro_f1_ci95_lo | macro_f1_ci95_hi | auroc | tn | fp | fn | tp | latency_ms_per_clip | size_mb | preset | method | w_bits | a_bits | n_calib | reparam_fp32_max_abs_err | theoretical_size_mb | quantized_params | unquantized_params | delta_macro_f1_vs_fp32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32_baseline | 0.583 | 0.684 | 0.721 | 0.582 | 0.782 | 0.644 | 0.680 | 0.618 | 0.746 | 0.777 | 1,043 | 290 | 539 | 751 | 0.717 | 21.70 | – | – | – | – | – | – | – | – | – | – |
| repq_w4a4 | 0.719 | 0.477 | 0.483 | 0.894 | 0.073 | 0.627 | 0.375 | 0.308 | 0.435 | 0.454 | 97 | 1,236 | 137 | 1,153 | 1.340 | – | w4a4 | RepQ-ViT PTQ (W4A4, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 4 | 4 | 64 | 0.000 | 2.861 | 5,357,952 | 45,506 | -0.305 |
| repq_w6a6 | 0.584 | 0.677 | 0.698 | 0.606 | 0.746 | 0.649 | 0.675 | 0.605 | 0.748 | 0.770 | 995 | 338 | 508 | 782 | 1.329 | – | w6a6 | RepQ-ViT PTQ (W6A6, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 6 | 6 | 64 | 0.000 | 4.200 | 5,357,952 | 45,506 | -0.005 |
| repq_w8a8 | 0.593 | 0.659 | 0.708 | 0.522 | 0.792 | 0.601 | 0.652 | 0.589 | 0.721 | 0.772 | 1,056 | 277 | 617 | 673 | 1.331 | – | w8a8 | RepQ-ViT PTQ (W8A8, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax) | 8 | 8 | 64 | 0.000 | 5.540 | 5,357,952 | 45,506 | -0.028 |

## 12. Where the source files are

- `results/<run>/`: one trained model: config, splits, history, test metrics, checkpoint, and `predictions_test.csv` where it was scored
- `results/robustness/`: sections 2, 3, 4, 7 and 8
- `results/compression_resnet_distilled_combined/`: section 5
- `results/compression_resnet_combined/`: section 6
- `results/compression_resnet/`: section 9, with FINDINGS.md and DEPLOY.md
- `results/compression/`: section 10, with FINDINGS.md, DEPLOY.md and DEPLOY_PICO.md
- `results/compression_ast/`: section 11
- `results/baseline_summary.csv`: earlier summary of the eight first baselines
- `logs/`: one log per training or compression stage
