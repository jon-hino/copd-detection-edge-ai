# Measuring the ResNet18 models on the STM32N6

Goal for one working day: flash, RAM and latency for five models on the
Neural-ART NPU, so the "real MCU or only theory" question gets a measured
answer. General protocol, timer fallback and the energy estimate are in
`results/compression/DEPLOY.md` (sections 4 and 5); this file only covers what
is different for ResNet18.

**Not verified.** ST Edge AI Core is not installed on the training PC, so no
command below has been run on these models. The command forms follow ST's
tutorial "How to validate a neural network on STM32N6"
(https://dev.st.com/edge-ai-docs/general/latest/en/docs/tutorials/how-to-validate-neural-networks-on-stm32n6.html)
as summarised by a web search; the page itself could not be opened from the
training PC. Check every flag against `stedgeai --help` and the documentation
shipped in your install (`<STEDGEAI_CORE_DIR>/Documentation/`).

## 1. What to measure, in this order

Files are in `results/compression_resnet/deploy/stm32n6/`. All take one input
`mel` [1, 1, 128, 157] float32 (log-mel scaled to 0..1) and return `logits`
[1, 2] float32. All are static batch 1, INT8 QDQ.

| # | File | Why | Flash est. | RAM est. | FLOPs |
|---|---|---|---|---|---|
| 1 | `int8_ptq.onnx` | reference; proves the toolchain works | 10.7 MB | 396 KB | 707.9 M |
| 2 | `prune70_int8.onnx` | best sequential result | 1.0 MB | 118 KB | 65.9 M |
| 3 | `geta_int8.onnx` | joint method; has `Clip` nodes | 1.8 MB | 396 KB | 380.1 M |
| 4 | `prune50_int8.onnx` | direct comparison for GETA | 2.7 MB | 198 KB | 180.9 M |
| 5 | `hybrid_prune_qat.onnx` | joint method; should equal #1 | 10.7 MB | 396 KB | 707.9 M |

If time runs short, 1–3 already test the main prediction. `prune30_int8.onnx`
and `prune0_int8.onnx` are there if you have time left. Skip
`geta_mixed_as_int8.onnx` (its accuracy is broken) and `fp32_baseline.onnx`
(float, CPU only, 42.6 MB).

The 10.7 MB models go to the board's external flash; programming them takes
noticeably longer than the small ones. Start with #2 if you want the fastest
first success, then do #1.

## 2. Per model

Run from the repository root. Replace `<M>` with the file stem (`int8_ptq`, …).

**a. Flash, RAM, NPU mapping (no board needed)**

```
stedgeai analyze -m results/compression_resnet/deploy/stm32n6/<M>.onnx --target stm32n6 --st-neural-art --output st_out/<M>
```

Record from the report: weights (flash), activations (RAM), and how many
epochs are hardware versus software.

**b. Generate, build and load the validation firmware**

```
stedgeai generate -m results/compression_resnet/deploy/stm32n6/<M>.onnx --target stm32n6 --st-neural-art --output st_out/<M>
python <STEDGEAI_CORE_DIR>/scripts/N6_scripts/n6_loader.py --n6-loader-config ./config_n6l.json
```

Board in development boot mode first. Start `config_n6l.json` from the example
shipped next to `n6_loader.py` rather than writing one by hand: it needs the
path of the generated `network.c`, the `NPU_Validation` project for your board,
and the STM32CubeIDE and STM32CubeProgrammer locations. Point `network.c` at
`st_out/<M>/` each time you switch model.

**c. Validate on target (this gives the latency)**

```
stedgeai validate -m results/compression_resnet/deploy/stm32n6/<M>.onnx --target stm32n6 --mode target -d serial:921600 > logs/n6_<M>.log
```

Do the first model without redirecting so you can see what happens. Record the
mean inference time in ms and keep the per-epoch table (it shows which layers
ran on the NPU and where the time went).

Random inputs are fine for latency. To also check correctness on real clips,
add `-vi results/compression_resnet/deploy/val_io.npz` (20 test clips in
`m_inputs_1`, shape [20, 1, 128, 157]). Whether it accepts that layout and the
extra arrays in the file is untested; if it complains, drop `-vi`.

## 3. Things to look for, specific to these models

1. **Is everything on the NPU?** The graphs contain only Conv, Add, MaxPool,
   GlobalAveragePool, Flatten, Gemm and Q/DQ, so the expectation is yes. Any
   software epoch is worth a line in the notes.
2. **GETA's `Clip` nodes.** GETA learned one clip per conv/fc input (21). The
   INT8 converter folded 9 of them into quantization ranges; 12 remain in
   `geta_int8.onnx` as `Clip` nodes, each with its own Q/DQ pair (44
   QuantizeLinear nodes against 33 in `int8_ptq.onnx`). If they run as separate
   or software epochs, GETA-INT8 pays a latency penalty that its FLOP count
   does not show. That would be a finding.
3. **Hybrid versus PTQ.** Same shapes, 60% of Hybrid's weights are zero. If the
   two latencies match, the sparsity bought nothing on this hardware.
4. **GETA versus prune 50%.** GETA's file is smaller (1.8 vs 2.7 MB) but it
   executes 2.1× the FLOPs and keeps the large early feature maps. Prediction:
   GETA is slower and uses twice the RAM.
5. **RAM.** The estimate assumes an ideal planner; the real figure includes the
   float input buffer (79 KB) and runtime overhead.
6. If a model fails to import or validate, record the error text. A model that
   does not deploy is a result.

A CPU-only run (same commands without `--st-neural-art`) of `prune70_int8`
would give an NPU speed-up figure. It is optional, and the unpruned model on
the CPU alone may take seconds per clip.

## 4. Recording results

Edit `results/compression_resnet/measured_latency.csv` (template already
there), one row per model and target:

```
key,target,latency_ms,flash_kb_measured,ram_kb_measured,notes
prune70_int8,stm32n6_npu,12.3,1010,140,"all epochs HW; 800 MHz; mean of validate run"
```

Then, in the `copd-decoder` env from the repository root:

```
python src/compression/summarize_resnet.py
```

This fills the latency and energy columns of `summary.csv` and redraws
`theory_vs_latency.png` with measured latency (it shows a desktop proxy until
then). The script never overwrites `measured_latency.csv`. The energy column is
an estimate (datasheet core-rail power × latency), as explained in the LEAN
guide.
