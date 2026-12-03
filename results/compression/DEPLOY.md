# Deploying the compressed LEAN models on the NUCLEO-N657X0-Q

This is the procedure for getting flash, RAM and latency numbers for each model
on the STM32N6 board, on both the Neural-ART NPU and the Cortex-M55 CPU, and
feeding them back into the results table.

**What was and was not verified.** Everything under "Artifacts" was generated and
checked on the training PC (ONNX Runtime output equality, shapes, file sizes).
ST Edge AI Core / X-CUBE-AI is **not installed on that PC**, so no `stedgeai`
command below has been run against these models. Commands are written from
ST's documentation; check flags against `stedgeai --help` for your installed
version. Flash and RAM in the table below are estimates from the ONNX graph, to
be replaced by `stedgeai analyze` output.

## 1. Artifacts

All in `results/compression/deploy/`:

| Model | File (`stm32n6/`) | Flash est. (weights) | Peak RAM est. | Notes |
|---|---|---|---|---|
| FP32 baseline | `fp32_baseline.onnx` | 581 KB | 1,568 KB | float32 everywhere, CPU only |
| INT8 PTQ | `int8_ptq.onnx` | 174 KB | 411 KB | |
| Prune 30% → INT8 | `prune30_int8.onnx` | 85 KB | 411 KB | |
| Prune 50% → INT8 | `prune50_int8.onnx` | 45 KB | 411 KB | |
| Prune 70% → INT8 | `prune70_int8.onnx` | 18 KB | 411 KB | smallest; no measurable accuracy loss |
| GETA-INT8 | `geta_int8.onnx` | 96 KB | 411 KB | has three `Clip` nodes (GETA's learned input ranges) |
| Hybrid (prune+QAT) | `hybrid_prune_qat.onnx` | 174 KB | 411 KB | 60% of weights are zero but stored densely |

- Every model also has a `<name>_unidir.onnx` twin (section 6).
- `val_io.npz`: 20 test clips (`m_inputs_1` = wave, `m_inputs_2` = mel) and the
  FP32 reference logits (`m_outputs_1`) for validate-on-target.
- `deploy_report.csv`: the estimates above plus the ONNX operator list per model.

**Model interface (all models).** Static batch 1.

| Tensor | Shape | Type | Contents |
|---|---|---|---|
| `wave` | [1, 80000] | float32 | 5 s of 16 kHz audio after the 50–2000 Hz band-pass |
| `mel` | [1, 128, 157] | float32 | log-mel in dB, scaled to 0..1 as `clip((dB + 80) / 80, 0, 1)` |
| `logits` | [1, 2] | float32 | class 0 = normal, class 1 = crackle and/or wheeze |

**Not deployable as-is**

| Model | Reason |
|---|---|
| GETA-mixed | Per-layer 4–6 bit weights from a learned non-linear quantizer. CMSIS-NN, X-CUBE-AI and Neural-ART kernels are 8-bit. Forcing it into INT8 (`geta_mixed/as_int8/`) works but is the same size as GETA-INT8. |
| Hybrid (full MoE) | Needs all three experts plus the gate in flash (607.5 KB total) and one full inference per expert, so 3× the latency of a single model. `hybrid_moe/lean_hybrid_moe.onnx` is a single merged graph if you want to try it anyway. |

## 2. What to expect before you start

- **The LSTM runs on the CPU in float32 in every model.** ONNX Runtime's static
  quantizer does not quantize LSTM, and the Neural-ART NPU does not accelerate
  LSTM/GRU. The LSTM is 94% of the baseline's FLOPs, so the NPU can only speed up
  the remaining 6% (conv + two FC layers). Expect NPU and CPU latency to be close
  for every model except the pruned ones, where the LSTM itself is smaller.
- **Peak RAM is the same for all INT8 models** because it is set by the two input
  buffers (312 KB waveform + 78 KB mel), not by the network.
- The interesting comparison is therefore latency of `prune50_int8` /
  `prune70_int8` (LSTM hidden size 16 / 10) against `geta_int8` and
  `hybrid_prune_qat` (LSTM untouched, hidden size 32).

## 3. Flash and RAM: `stedgeai analyze`

For each model, NPU build:

```
stedgeai analyze --model results/compression/deploy/stm32n6/int8_ptq.onnx \
    --target stm32n6 --st-neural-art --output st_out/int8_ptq_npu
```

CPU-only build (same model, no NPU):

```
stedgeai analyze --model results/compression/deploy/stm32n6/int8_ptq.onnx \
    --target stm32n6 --output st_out/int8_ptq_cpu
```

From each report record the **weights/flash (ro)** and **activations/RAM (rw)**
totals, and for the NPU build the list of layers ("epochs") mapped to hardware
versus software. Put flash and RAM into `measured_latency.csv` (section 5).

Things to check in the report:
1. Whether the LSTM import succeeds at all (if not, section 6).
2. In the NPU build, which nodes are hardware epochs. If the conv/FC layers show
   as software, the NPU is contributing nothing for this model, which is itself a
   result worth recording.
3. `fp32_baseline.onnx` is float32, so it only makes sense as a CPU build.

## 4. Latency

### Option A: validate on target (preferred, also checks correctness)

1. Generate the network for the chosen build (`stedgeai generate` with the same
   arguments as `analyze`).
2. Build and load ST's validation firmware. For the N6 this is the
   `NPU_Validation` project driven by
   `<STEDGEAI_CORE_DIR>/scripts/N6_scripts/n6_loader.py` (set the STM32CubeIDE,
   STM32CubeProgrammer and project paths in its config JSON first). The
   NUCLEO-N657X0-Q has no internal flash: the firmware is loaded to RAM or to the
   external Octo-SPI flash, with the BOOT switch in development mode.
3. Run:

```
stedgeai validate --model results/compression/deploy/stm32n6/int8_ptq.onnx \
    --target stm32n6 --mode target --desc serial:921600 \
    --valinput results/compression/deploy/val_io.npz
```

The report gives inference time per run and per layer, and compares the board's
outputs with the reference. Record the **mean inference time in ms**. The
per-layer breakdown tells you directly how much of the time is the LSTM.

If `--valinput` rejects the two-input `.npz` key names, run validation with
random inputs (omit `--valinput`): latency does not depend on the input values.

### Option B: timer around the inference call

In your own STM32CubeIDE project, wrap the inference call with the cycle counter:

```c
CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
DWT->CYCCNT = 0;
DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;

uint32_t t0 = DWT->CYCCNT;
/* NPU build:  LL_ATON_RT_Main(&NN_Instance_Default);
   CPU build:  the generated network run function */
uint32_t cycles = DWT->CYCCNT - t0;
float ms = 1000.0f * (float)cycles / (float)SystemCoreClock;
```

At 800 MHz the 32-bit counter wraps after 5.4 s, so if an inference could take
longer than that use `HAL_GetTick()` instead.

### Protocol (use the same one for every model)

- Confirm the clock: 800 MHz CPU (overdrive) and note it in the `notes` column.
  If you run at 600 MHz, say so, and use the same setting for all models.
- Discard the first inference, then take the median of at least 20 runs.
- Same optimisation level (`-O2` or `-Ofast`) for every build.
- This measures model inference only. Band-pass filtering and mel-spectrogram
  extraction are not included and would add to a real pipeline.

## 5. Recording results

Edit `results/compression/measured_latency.csv`. One row per model and target
(`stm32n6_npu`, `stm32n6_cpu`, `pico2`):

```
key,target,latency_ms,flash_kb_measured,ram_kb_measured,notes
int8_ptq,stm32n6_npu,123.4,201.5,412.0,"800 MHz, -O2, median of 20"
```

Then regenerate the table and plots:

```
python src/compression/summarize.py
```

This fills the latency and energy columns of `summary.csv` and redraws
`theory_vs_latency.png` with measured latency instead of the desktop proxy.
`summarize.py` never overwrites `measured_latency.csv`.

### Energy estimate

`energy_est_mj = active power × measured latency`, an **estimate**, not a
measurement:

| Board | Active power used | Source |
|---|---|---|
| STM32N6 (NPU and CPU rows) | 172 mA × 0.89 V = 153 mW | DS14791 Rev 11, Table 34: IDDCORE typical, Run mode, 800 MHz, all peripherals enabled, 25 °C, external SMPS |
| Pico 2 | 9.38 mA × 5 V = 46.9 mW | Raspberry Pi Pico 2 datasheet, Table 2: VBUS current, CoreMark single core |

The STM32N6 figure is the core rail only. It leaves out the I/O rails, the
external flash, regulator losses and any extra draw while the NPU is active, and
it uses one number for both NPU and CPU runs, so energy differences between
models come entirely from latency. The Pico 2 figure is for the whole board. Do
not compare the two boards' energy numbers as if they were measured the same way.
For a real energy figure, measure board current with a shunt or power monitor.

## 6. If the converter rejects the model

| Symptom | What to try |
|---|---|
| LSTM import fails, or the error mentions `direction` / bidirectional | Use `<name>_unidir.onnx`. Same weights with the BiLSTM written as two forward LSTMs, the second fed a time-reversed copy of the sequence (a `Slice` with step −1). Outputs match the primary file exactly on the 20 validation clips. |
| `Slice` with negative step rejected in the `_unidir` file | Reverse the pooled waveform in firmware and export a three-input variant; `LEANUnidir` in `src/compression/deploy_prep.py` is the place to change. |
| Two-input model rejected | Unlikely (multi-input is supported), but if so, record the error text and report it. |
| `ReduceMean` / `Slice` after the conv not supported on the NPU | They come from the exact replacement of `AdaptiveAvgPool2d((8, 8))` on a 64×78 map (non-uniform bins). They fall back to CPU; the cost is small. |
| RAM much higher than the estimate | Check whether the LSTM's unused full-sequence output is being allocated (up to 1.25 MB at hidden size 32). The deploy files already drop that output from the graph. |

Record any failure and its error message in the `notes` column: a model that
does not import is a result.

## 7. Regenerating the artifacts

```
python src/compression/deploy_prep.py
```

Run it from the repository root in the `copd-decoder` environment after any
change to the compressed models.
