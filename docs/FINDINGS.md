# Compression benchmark for `lean_icbhi`: findings

**Question.** Do joint pruning+quantization methods (GETA, Hybrid Compression)
beat simple sequential prune → quantize on a real microcontroller, or only on
theoretical metrics?

**Answer so far.** Board latency has not been measured yet, so the hardware half
of the question is open. On everything that can be measured off-board, the joint
methods did not beat sequential prune → INT8 on this model:

- Sequential pruning gives the smallest model (42.5 KB, 14× smaller than FP32)
  and the largest cut in computation (7.3× fewer FLOPs).
- GETA-INT8 is 1.7× larger than sequential prune 50% and executes 3.4× more
  FLOPs. Hybrid (prune+QAT) is byte-for-byte the same size and FLOPs as plain
  INT8 PTQ.
- No method's accuracy can be separated from any other's. The test set has 19
  patients and every 95% confidence interval spans roughly ±0.12 macro-F1.

The reason is architectural. LEAN's BiLSTM over 5,000 timesteps is 94% of the
FLOPs, and neither joint method can shrink it: GETA has no LSTM support, and
Hybrid's global magnitude pruning puts its zeros in `fc1` instead.

## Results

All rows scored by `src/compression/evaluate.py` on
`results/lean_icbhi/test_split.csv` (871 chunks, 19 patients). Full table with
confidence intervals: `summary.csv`. Plot: `pareto.png`.

| Method | macro-F1 | 95% CI | Size | FLOPs | BOPs | Deployable |
|---|---|---|---|---|---|---|
| FP32 lean baseline | 0.539 | 0.39–0.65 | 590.5 KB | 50.4 M | 50.4 M | yes (CPU) |
| INT8 PTQ | 0.553 | 0.41–0.66 | 198.8 KB | 50.4 M | 47.6 M | yes |
| Fine-tune only → INT8 (control) | 0.566 | 0.43–0.66 | 198.8 KB | 50.4 M | 47.6 M | yes |
| Prune 30% → INT8 | 0.566 | 0.44–0.66 | 109.9 KB | 25.8 M | 23.9 M | yes |
| Prune 50% → INT8 | 0.568 | 0.44–0.67 | 69.9 KB | 14.9 M | 13.5 M | yes |
| Prune 70% → INT8 | 0.571 | 0.44–0.66 | 42.5 KB | 6.9 M | 6.1 M | yes |
| Prune 50% → INT8, conv+fc1 only (control) | 0.565 | 0.43–0.67 | 97.4 KB | 48.8 M | 47.5 M | yes |
| GETA-INT8 | 0.593 | 0.46–0.69 | 122.3 KB | 50.3 M | 47.5 M | yes |
| GETA-mixed (4–6 bit weights) | 0.572 | 0.44–0.67 | 65.0 KB (theoretical) | 50.3 M | 47.5 M | **no** |
| GETA-mixed forced into INT8 | 0.552 | 0.42–0.65 | 122.3 KB | 50.3 M | 47.5 M | yes |
| Hybrid (prune+QAT), 60% sparse | 0.565 | 0.43–0.67 | 198.8 KB | 50.4 M | 47.6 M | yes |
| Hybrid (full MoE), 3 experts | 0.613 | 0.49–0.73 | 607.5 KB | 151.2 M | 142.7 M | **no** |
| ResNet18 FP32 (reference) | 0.646 | n/a | 42.6 MB | 712 M | 712 M | not attempted |
| EfficientAT FP32 (reference) | 0.501 | n/a | 5.8 MB | 24 M | 24 M | not attempted |
| AST FP32 (reference) | 0.493 | n/a | 325.8 MB | ≥15.5 G | ≥15.5 G | exceeds both boards' flash |

CI = patient-clustered bootstrap. Size = ONNX file. FLOPs = multiply-accumulates
for one 5 s clip. BOPs = FLOPs × weight bits × activation bits / 1024, summed per
layer using the bit widths actually present in the artifact.

## What worked

- **INT8 PTQ** (ONNX Runtime, QDQ, per-channel): 3× smaller file, no accuracy
  loss.
- **Structured pruning then INT8**: up to 14× smaller and 7.3× fewer FLOPs with
  no measurable accuracy loss, because pruning LSTM hidden units (32 → 10 at
  70%) cuts the dominant cost roughly quadratically.
- **GETA-INT8**: trained and exported to a real INT8 file that reproduces GETA's
  own simulated accuracy (0.593 vs 0.595).
- **Hybrid (prune+QAT)**: trained to 60% global sparsity with no accuracy loss.
- **TFLite for the Pico 2**: fully INT8 models of 30–165 KB with unchanged
  accuracy (see `DEPLOY_PICO.md`).

## What did not work, or needed a workaround

| Tool | Problem | What was done |
|---|---|---|
| ONNX Runtime static quantization | Does not quantize LSTM. Every "INT8" ONNX model keeps the LSTM in float32, so BOPs fall only 6% while the file shrinks 3×. | Reported as is; BOPs are computed per layer from the real bit widths. |
| ONNX export | `AdaptiveAvgPool2d((8,8))` on a 64×78 map cannot be exported. | Replaced at export by an exactly equivalent static pooling (verified to 1e-7). |
| torch-pruning 1.6 | Automatic dependency tracing crashes on LEAN; with the LSTM hidden it prunes the wrong `fc1` columns; its LSTM pruner slices the wrong dimensions. | Used its low-level channel-pruning functions with hand-declared couplings plus custom LSTM slicing, checked by an equivalence test. |
| GETA | Needs PyTorch ≤ 2.4. Cannot prune or quantize LSTM. Its MAC counter reports 3.0 M for this model because it omits the LSTM's 47.4 M. `construct_subnet()` returns a network that does not run (reproduced on a minimal quantized conv→flatten→linear model). | Separate `copd-geta` env; the groups GETA zeroed were sliced with the verified pruning code (matches GETA's group-sparse model to 1e-8). |
| GETA | Its trained function includes learned activation clips (it clips the 0–1 mel input at 0.47). Dropping them collapses accuracy to 0.49. | Kept as ONNX `Clip` nodes in the export. |
| GETA | The released code does not enforce the activation bit range: activations ended at 5–9 bits in both configs. | Reported the learned values (`geta_log.json`). |
| Hybrid Compression | `torch.ao.quantization` cannot QAT an `nn.LSTM`. | Fake-quant on conv and FC layers only (the layers that are INT8 in the artifact). |
| onnx2tf 1.28.8 | Fails on this model's LSTM node. | TFLite built from an equivalent Keras graph with copied weights. |

## Joint versus sequential

**GETA.** With a 50% group-sparsity target, GETA removed 72 of 128 `fc1` units
and nothing else: no conv channels, and the LSTM is out of its reach. That
halves the parameter count but removes 0.2% of the FLOPs. Head to head on the
same test chunks, GETA-INT8 minus sequential prune 50% is +0.025 macro-F1 (95%
CI −0.003 to +0.057), and against the control that prunes only the layers GETA
can prune it is +0.028 (−0.001 to +0.062). GETA-INT8 has the highest point
estimate among deployable models, but the intervals include zero, it is one seed,
and it costs 1.7× the flash and 3.4× the FLOPs of sequential prune 50%.

**GETA-mixed versus GETA-INT8** is the theory-versus-deployment gap in miniature.
On paper the mixed model is 65.0 KB (conv 6-bit, `fc1` 4-bit, `fc2` 6-bit
weights). No MCU INT8 kernel runs those widths, so it must be stored as INT8,
where it is 122.3 KB, identical to GETA-INT8, and scores 0.552 instead of 0.572.
Its BOPs are the same as GETA-INT8 to three digits either way, because the
unquantized LSTM dominates.

**Hybrid Compression.** Global magnitude pruning made `fc1` 63% sparse but the
LSTM only about 10% sparse and the conv 6%. `fc1` holds 94% of the parameters
and 0.3% of the FLOPs. So even the theoretical FLOP count that assumes zeros are
free falls only 10% (50.4 M → 45.2 M), and the theoretical sparse size is 82 KB.
The real artifact is unchanged: 198.8 KB and 50.4 M FLOPs, because dense kernels
store and multiply every zero. Hybrid minus sequential prune 50% is −0.003
(−0.012 to +0.007).

**MoE.** Highest point estimate (0.613), but 3× the flash and 3× the compute of
one expert, and the gate collapsed onto one expert (mean gate weights 0.00 /
0.20 / 0.80). MoE minus a single Hybrid model is +0.047 (−0.001 to +0.131).

**Fine-tuning, not compression, explains the small gain over the baseline.** The
control that fine-tunes with the same recipe and removes nothing scores 0.566,
the same as the pruned and Hybrid models. The baseline checkpoint predicts
"abnormal" too often (sensitivity 0.79, specificity 0.32); a few more epochs
rebalance it.

## What the board measurements should show

These are predictions to test, not results:

1. Latency should track LSTM hidden size. Prune 30/50/70% should be clearly
   faster; GETA-INT8 and Hybrid should be close to INT8 PTQ.
2. The NPU should help little. Neural-ART does not accelerate LSTM, so only the
   conv and FC layers (6% of FLOPs) can move to it.
3. If both hold, FLOPs of the *executed dense* model will predict latency well,
   sparse-theoretical FLOPs and parameter count will not, and the joint methods'
   advantage will exist only in theoretical size.

Peak RAM is the same (~411 KB estimated) for every INT8 model: it is set by the
two input buffers (312 KB waveform + 78 KB mel), not by the network.

## Limitations

- **The baseline is barely above chance.** Macro-F1 0.539 with a CI of 0.39–0.65;
  training loss stays near 0.68 (chance is 0.69). A model with little signal has
  little to lose, so "no accuracy loss" here is weak evidence that these
  compression ratios are safe on a model that works.
- **Small, imbalanced test set.** 19 patients, 871 overlapping chunks, 55%
  positive; two patients contribute a third of the chunks. Differences under
  about 0.1 macro-F1 are not resolvable.
- **Single seed.** Fine-tuning is not bit-reproducible on the GPU (a repeat of
  the Hybrid run moved macro-F1 by 0.002). Eleven compressed variants were compared against the baseline without
  multiple-comparison correction, so an interval that just excludes zero
  (GETA-INT8 and MoE against the baseline) should not be read as significant.
- **Single model.** LEAN is LSTM-dominated, which is the worst case for GETA and
  for global magnitude pruning. The ranking could differ on a CNN.
- **Single board, not yet measured.** No latency, and flash/RAM are estimates
  from the ONNX graph, not `stedgeai analyze` output. The ST toolchain was not
  available on the training PC, so import of the LSTM by ST Edge AI Core is
  untested (a unidirectional fallback is provided).
- **Energy is an estimate**: datasheet current × voltage × latency, core rail
  only for the STM32N6.
- **Inference only.** Band-pass filtering and mel extraction on the device are
  not included.
- **Method fidelity.** GETA and Hybrid were run for 10–14 epochs with one
  hyper-parameter setting each. The Hybrid implementation follows the brief
  (plain PyTorch, pruning and QAT in one run) and differs from the paper, which
  uses NNI, gives no hyper-parameters, and describes pruning and quantization as
  sequential steps.
- **Reference rows** use each baseline's own `test_metrics.json` (same test
  split) and have no confidence intervals. AST FLOPs are a lower bound.

## Three points where the brief's assumptions did not hold

1. **Labels are not COPD.** The pipeline labels each 5 s chunk as "crackle or
   wheeze present", so every number here is for abnormal-sound detection.
2. **ResNet18 fits the STM32N6.** 42.6 MB FP32 (about 10.7 MB as INT8) against
   64 MB flash, and about 1.6 MB peak activations against 4.2 MB SRAM. It is
   all-convolutional, so it is also the kind of model the NPU accelerates, and
   it has the best accuracy (0.646). Only AST exceeds the board. It was not
   compressed, per the brief, but it may be the more interesting NPU candidate.
3. **Memory is not the constraint on either board for LEAN.** Every INT8 variant
   fits the Pico 2's 4 MB flash; RAM is marginal there only for the unpruned
   model.

## Reproduce

Run from the repository root.

```
# copd-decoder env
python src/compression/evaluate.py --selftest
python src/compression/size_table.py
python src/compression/run_ptq.py
python src/compression/run_prune.py
python src/compression/run_prune.py --ratios 0.0             # fine-tune-only control
python src/compression/run_prune.py --ratios 0.5 --no-lstm   # GETA-matched control
python src/compression/run_hybrid.py
python src/compression/run_moe.py
# copd-geta env (environment-geta.yml)
python src/compression/run_geta.py --config int8
python src/compression/run_geta.py --config mixed
# copd-decoder env
python src/compression/geta_finalize.py
python src/compression/deploy_prep.py
python src/compression/summarize.py
```

Next step: follow `DEPLOY.md`, fill `measured_latency.csv`, and re-run
`summarize.py`.
