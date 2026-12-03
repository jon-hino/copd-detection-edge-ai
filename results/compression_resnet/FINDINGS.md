# Compression benchmark for `resnet_icbhi` (ResNet18): findings

**Question.** Do joint pruning+quantization methods (GETA, Hybrid Compression)
beat simple sequential prune → quantize on a real microcontroller, or only on
theoretical metrics? The LEAN benchmark (`results/compression/FINDINGS.md`)
could not say much: that model is near chance and LSTM-dominated. This repeats
the same methods on ResNet18, the only ICBHI model here with real signal, and
all-convolutional.

**Answer so far.** Board latency has still not been measured, so the hardware
half of the question stays open. On everything measurable off-board, the joint
methods did not beat sequential prune → INT8 on ResNet18 either:

- Sequential pruning gives the smallest deployable model (1.0 MB, 42× smaller
  than FP32) and the largest cut in computation (10.7× fewer FLOPs), at
  macro-F1 0.611 against 0.645 for the FP32 baseline.
- GETA-INT8 is 1.8× larger than sequential prune 70%, executes 5.8× more FLOPs,
  and scores lower (0.562). Its interval against INT8 PTQ excludes zero
  (−0.183 to −0.016), on the losing side.
- Hybrid (prune+QAT) keeps the baseline accuracy (0.646) but is byte-for-byte
  the same size and FLOPs as plain INT8 PTQ, exactly as on LEAN.
- GETA-mixed looks best on paper (0.650 at a theoretical 1.0 MB) and collapses
  to 0.473 when exported. The cause was isolated: a learned non-linear
  activation function that no INT8 kernel implements.

Unlike LEAN, nothing in the architecture blocks the joint methods here. They
had a fair target and still did not come out ahead.

## Results

All rows scored by `src/compression/evaluate.py` on
`results/resnet_icbhi/test_split.csv` (871 chunks, 19 patients; verified to be
the same chunks, order and labels as LEAN's test split). Full table:
`summary.csv`. Head-to-head differences: `pairwise_comparisons.csv`. Plot:
`pareto.png`.

| Method | macro-F1 | 95% CI | Size | FLOPs | BOPs | Flash est. | RAM est. | Deployable |
|---|---|---|---|---|---|---|---|---|
| FP32 ResNet18 baseline | 0.645 | 0.55–0.74 | 42.6 MB | 707.9 M | 707.9 M | 42.6 MB | 1584 KB | yes |
| INT8 PTQ | 0.642 | 0.55–0.73 | 10.8 MB | 707.9 M | 44.2 M | 10.7 MB | 396 KB | yes |
| Fine-tune only → INT8 (control) | 0.628 | 0.52–0.71 | 10.8 MB | 707.9 M | 44.2 M | 10.7 MB | 396 KB | yes |
| Prune 30% → INT8 | 0.605 | 0.50–0.69 | 5.3 MB | 345.1 M | 21.6 M | 5.3 MB | 272 KB | yes |
| Prune 50% → INT8 | 0.589 | 0.53–0.65 | 2.7 MB | 180.9 M | 11.3 M | 2.7 MB | 198 KB | yes |
| Prune 70% → INT8 | 0.611 | 0.49–0.71 | 1.0 MB | 65.9 M | 4.1 M | 1.0 MB | 118 KB | yes |
| GETA-INT8 | 0.562 | 0.48–0.60 | 1.9 MB | 380.1 M | 23.8 M | 1.8 MB | 396 KB | yes |
| GETA-mixed (4–6 bit weights) | 0.650 | 0.57–0.73 | 1.0 MB (theoretical) | 400.6 M | 21.1 M | n/a | n/a | **no** |
| GETA-mixed forced into INT8 | 0.473 | 0.39–0.56 | 1.8 MB | 400.6 M | 25.0 M | 1.8 MB | 396 KB | yes, but broken |
| Hybrid (prune+QAT), 60% sparse | 0.646 | 0.56–0.72 | 10.8 MB | 707.9 M | 44.2 M | 10.7 MB | 396 KB | yes |

CI = patient-clustered bootstrap. Size = ONNX file. FLOPs = multiply-accumulates
for one 5 s clip, BatchNorm folded into the convolutions. BOPs = FLOPs × weight
bits × activation bits / 1024, per layer, from the bit widths actually present
in the artifact. **Flash and RAM are estimates** computed from the ONNX graph
(weights as stored; peak live activations under an ideal planner). ST Edge AI
Core was not installed, so they are not `stedgeai analyze` output and no model
has been imported by the ST toolchain.

"Deployable" means a standard INT8 QDQ ONNX file using only Conv, Add, MaxPool,
GlobalAveragePool, Flatten and Gemm (plus Clip for the GETA models). All of
those fit the STM32N6's 64 MB flash and 4.2 MB SRAM on the estimates.

## What worked

- **Baseline reproduction.** PyTorch on the GPU reproduces
  `test_metrics.json` exactly ([[195,193],[101,382]]). The FP32 ONNX file gives
  [[194,194],[101,382]]. That is not an export error: PyTorch on the CPU agrees
  with ONNX, the GPU runs convolutions in TF32, and the one flipped chunk has a
  logit margin of 0.003.
- **INT8 PTQ.** 4× smaller, 16× fewer BOPs, no measurable accuracy change
  (−0.002, CI −0.018 to +0.011, 95% of predictions unchanged). On ResNet every
  weight-bearing layer is INT8; on LEAN the LSTM stayed float and BOPs fell 6%.
- **Structured pruning.** torch-pruning's automatic dependency tracing works on
  ResNet18 with no workaround (it failed on LEAN). Each pruned network matches
  the original with the same channels zeroed to 1e-6.
- **GETA training.** It traces the model, 12 of 13 parameter groups are
  prunable (all but the 2-class output), it reaches the 50% group-sparsity
  target exactly, and its MAC counter is correct here (707.9 M; on LEAN it
  omitted the LSTM). GETA-INT8's real INT8 file reproduces GETA's own
  simulation: 0.562 against 0.567 (difference −0.005, CI −0.035 to +0.029).
- **Hybrid.** Trained to 60% global sparsity with fake-quant on every layer and
  no accuracy loss.

## What did not work, or needed a workaround

| Tool | Problem | What was done |
|---|---|---|
| GETA | `construct_subnet()` returns a network that does not run: conv outputs are sliced, the layers consuming them are not (`weight of size [99, 128, 3, 3], expected input … to have 128 channels, but got 108`). Same failure as on LEAN. | Channels that are exactly zero in every coupled layer are removed with torch-pruning. The result matches GETA's group-sparse network to 4e-15 (float64) and has the widths GETA's own broken subnet reports. |
| GETA | Its weights only make sense with its learned activation clips. Without them logits reach 4e4 instead of about 1.6. | Clips kept as ONNX `Clip` in front of every conv and fc. |
| GETA | The activation bit range is not enforced. With bits "locked to 8" the learned activation widths are 7–12; in the mixed config 6–15. | Reported as learned (`geta_log.json`). The INT8 file uses 8-bit activations regardless. |
| GETA-mixed | The learned activation quantizer raises each layer's input to a power *t* (1.00–1.17 here). No INT8 MCU kernel does that. | Not deployable. See the next section. |
| Hybrid | Unstructured zeros do not shrink a dense INT8 file or its FLOPs. | Reported as is, with the sparse-theoretical numbers alongside. |
| This benchmark | The first run of the GETA finalize step failed on its own equivalence check: it compared float32 outputs of the unclipped network, where round-off is about 1e-2. | Check moved to the clipped network in float64; the step was re-run without retraining (`DONE.txt` records both runs). |

## Joint versus sequential

**GETA-INT8.** GETA spent its 50% sparsity budget where parameters are, not
where computation is. It removed nothing from the stem, `layer1` or the first
conv of `layer2`, and 90% of the channels inside the `layer4` blocks. Parameters fall 6.1×
(11.2 M → 1.8 M) but FLOPs only 1.9×, and peak RAM does not move because the
large early feature maps are untouched. Uniform 50% pruning cuts parameters
4.0× and FLOPs 3.9×.

| GETA-INT8 minus | Δ macro-F1 | 95% CI | Size ratio | FLOP ratio |
|---|---|---|---|---|
| Prune 70% → INT8 | −0.049 | −0.153 to +0.041 | 1.8× larger | 5.8× more |
| Prune 50% → INT8 | −0.027 | −0.112 to +0.025 | 0.68× | 2.1× more |
| Fine-tune only (control) | −0.066 | −0.145 to +0.001 | | |
| INT8 PTQ | −0.081 | −0.183 to −0.016 | | |

Prune 70% is smaller, cheaper and has the higher point estimate, so GETA-INT8
is dominated on every axis measured. The accuracy intervals against the pruned
models include zero.

**GETA-mixed is the theory-versus-deployment gap, with a cause.** GETA's own
simulation scores 0.650 with 4–6 bit weights, a theoretical 1.0 MB. Stored as a
real INT8 file it is 1.8 MB and scores 0.473 (difference −0.176, CI −0.237 to
−0.105); it predicts "abnormal" for 96% of positives and 87% of negatives. The
loss is not from INT8 rounding: the same weights in an FP32 container already
score 0.468. Rebuilding the activation function piece by piece on the exported
weights shows what is missing:

| Activation function in front of each layer | macro-F1 |
|---|---|
| Clip only (what the export keeps) | 0.468 |
| Clip + quantization step | 0.465 |
| Clip + power *t* | 0.652 |
| Clip + power *t* + step (GETA's function) | 0.651 |

The network was trained through a per-layer power function and depends on it.
A per-layer 256-entry lookup table could in principle reproduce it on int8
activations, but standard INT8 kernels and the Neural-ART NPU have no such
operator, and it was not attempted. In the INT8 config *t* is fixed at 1, which
is why GETA-INT8 exports cleanly. On LEAN the same gap was small (0.572 →
0.552) because only three layers were quantized.

**Hybrid Compression.** Global magnitude pruning reached 60% sparsity, 28–74%
per layer, heaviest in `layer4`. Counting only nonzero weights, FLOPs fall 48%
(707.9 M → 371.1 M) and the weights would need 4.3 MB. The real artifact is
unchanged at 10.8 MB and 707.9 M FLOPs, because dense kernels store and
multiply every zero. Hybrid minus INT8 PTQ is +0.003 (−0.049 to +0.041); minus
prune 50% it is +0.057 (−0.004 to +0.119). It is the best joint result and it
is indistinguishable from doing nothing but PTQ.

**The fine-tune-only control did not help here.** On LEAN, extra fine-tuning
alone raised macro-F1 by 0.027 and explained every "gain". On ResNet the same
control scores 0.628 against 0.642 for INT8 PTQ (−0.015, CI −0.081 to +0.038).
The baseline is already overfit (training loss 0.05, validation loss 1.7), so
there is nothing left to learn. More telling is that the control and PTQ, the
same architecture with nothing removed, agree on only 80% of test chunks. That
is the noise floor: pruned models agree with the control on 66–77%.

## LEAN versus ResNet18

Same methods, same test chunks, each relative to its own FP32 baseline
(`lean_vs_resnet.csv`):

| | LEAN | ResNet18 |
|---|---|---|
| FP32 macro-F1 | 0.539 (near chance) | 0.645 |
| INT8 PTQ: size / BOPs reduction | 3.0× / 1.06× | 4.0× / 16× |
| Prune 70% → INT8: size / FLOPs reduction | 14× / 7.3× | 42× / 10.7× |
| Prune 70% → INT8: Δ macro-F1 | +0.032 | −0.034 (−0.092 to +0.009) |
| GETA-INT8: size / FLOPs reduction | 4.8× / 1.002× | 23× / 1.9× |
| GETA-INT8: Δ macro-F1 | +0.054, highest deployable | −0.083, lowest working deployable |
| GETA-mixed, simulated → stored as INT8 | 0.572 → 0.552 | 0.650 → 0.473 |
| Hybrid: size and FLOPs versus INT8 PTQ | identical | identical |
| Fine-tune-only control: Δ macro-F1 | +0.027 | −0.017 |

- **What held on both models.** Sequential pruning is on the size and FLOP
  frontier. Hybrid produces the same artifact as PTQ. GETA's subnet export is
  broken and its sub-8-bit models are not deployable. No accuracy difference
  between deployable methods is resolved by 19 test patients.
- **What changed.** On LEAN every compressed model scored above the baseline,
  which was read as "little signal, little to lose". On ResNet every pruned
  model scores 0.02–0.06 below the baseline. The direction is consistent with a
  real cost of pruning, but only two intervals exclude zero, both narrowly and
  without correction for nine comparisons (prune 30%: −0.079 to −0.011;
  GETA-INT8: −0.191 to −0.013).
- **GETA's ranking flipped**, from the best point estimate on LEAN to the worst
  on ResNet. Both are single seeds inside wide intervals, so neither is
  evidence about GETA's accuracy. What is stable is its cost: it prunes for
  parameter count, not FLOPs.
- **LEAN's explanation no longer applies.** There the joint methods could not
  touch the LSTM that held 94% of the FLOPs. ResNet18 is exactly the model they
  were designed for, and the outcome is the same.

## Pico 2

The unpruned INT8 ResNet (10.7 MB) and prune 30% (5.3 MB) do not fit the Pico
2's 4 MB flash. Prune 50% (2.7 MB), prune 70% (1.0 MB) and both GETA INT8
files (1.8 MB) do, on the weight estimate, before the firmware and runtime are
added. Estimated peak RAM is 118 KB for prune 70%, 198 KB for prune 50% and
396 KB for the GETA models against 520 KB of SRAM; 396 KB leaves little for a
runtime. This is a size check only. No TFLite conversion of the ResNet was
attempted, and 66 M multiply-accumulates per clip on a Cortex-M33 without an
NPU has not been timed.

## What the board measurements should show

Predictions to test, not results:

1. The NPU should matter here. Every layer is a convolution or the final fc,
   in INT8, so the whole network should map to Neural-ART. On LEAN only 6% of
   FLOPs could.
2. Latency should track dense FLOPs: prune 70% fastest, then prune 50%, then
   prune 30% and GETA-INT8 close together (345 M and 380 M), then PTQ and
   Hybrid together.
3. If that holds, GETA-INT8 will be slower than prune 50% despite the smaller
   file, and Hybrid's 48% sparse-FLOP saving will not appear at all.
4. Check that the GETA `Clip` nodes fuse into the quantization range on the
   NPU. If they fall back to the CPU, GETA-INT8 will be slower than its FLOPs
   suggest.

`theory_vs_latency.png` currently shows desktop ONNX Runtime latency as a
labelled host proxy. `measured_latency.csv` is an empty template; fill it and
re-run `summarize_resnet.py`.

## Limitations

- **Unstable baseline.** `resnet_icbhi` validation macro-F1 moves between 0.50
  and 0.65 from one epoch to the next, and the selected checkpoint is the
  single high epoch. Every fine-tuned variant is selected on the same noisy
  1,152-chunk validation set, and none reached the baseline's 0.651 there
  (the selected checkpoints score 0.55–0.62).
- **Small test set.** 19 patients, 871 overlapping chunks. Confidence intervals
  are about ±0.09 macro-F1; differences under that are not resolved.
- **Single seed, uncorrected comparisons.** Fine-tuning is not bit-reproducible
  on the GPU. An interval that just excludes zero should not be called
  significant.
- **No hardware numbers.** No latency, and flash/RAM are graph estimates. No
  ONNX file has been through `stedgeai`.
- **Method fidelity.** GETA and Hybrid ran 12–16 epochs with one
  hyper-parameter setting each (GETA: README learning rates, 50% group
  sparsity; Hybrid: 60% sparsity). GETA's validation score swung from 0.31 to
  0.62 during pruning, so more tuning could change its accuracy; it would not
  change where it prunes or what an INT8 kernel can run. Hybrid follows the
  brief (plain PyTorch) rather than the paper's NNI pipeline.
- **MoE was not run** on ResNet18.
- **Labels are not COPD.** As in the LEAN benchmark, each 5 s chunk is labelled
  "crackle or wheeze present".
- **Inference only.** Band-pass filtering and mel extraction on the device are
  not included.

## Reproduce

Run from the repository root. `run_resnet_compression.bat` runs every stage
below except the last line and writes `DONE.txt`.

```
# copd-decoder env, with COMPRESSION_MODEL=resnet
python src/compression/evaluate.py --selftest
python src/compression/run_ptq.py
python src/compression/run_prune_resnet.py            # 0 (control) / 30 / 50 / 70 %
python src/compression/run_hybrid_resnet.py
# copd-geta env
python src/compression/run_geta_resnet.py --config int8
python src/compression/run_geta_resnet.py --config mixed
# copd-decoder env
python src/compression/geta_finalize_resnet.py
python src/compression/deploy_prep_resnet.py
python src/compression/summarize_resnet.py
```

Deployment files: `deploy/stm32n6/*.onnx`, with 20 test clips and reference
logits in `deploy/val_io.npz` and estimates in `deploy/deploy_report.csv`.
