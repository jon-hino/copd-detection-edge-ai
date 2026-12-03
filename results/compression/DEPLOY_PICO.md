# Running the compressed LEAN models on a Raspberry Pi Pico 2

Secondary board: RP2350, Cortex-M33 at 150 MHz, 520 KB SRAM, 4 MB flash, no NPU.
Runtime: TensorFlow Lite Micro (TFLM) built with the Pico SDK.

**What was and was not verified.** The `.tflite` files were generated and scored
on the PC with the TFLite reference interpreter (accuracy below). Nothing has
been built for or run on a Pico: the firmware steps are instructions, and the
arena sizes are estimates until you read the real value on the board.

## 1. Models

In `results/compression/deploy/pico2/`:

| Model | INT8 file | Flash | Arena est. | Test macro-F1 (TFLite INT8) | ONNX INT8 macro-F1 | Fits Pico 2 |
|---|---|---|---|---|---|---|
| Prune 70% | `prune70_int8_int8.tflite` | 30 KB | 201 KB | 0.566 | 0.571 | yes |
| Prune 50% | `prune50_int8_int8.tflite` | 54 KB | 274 KB | 0.568 | 0.568 | yes |
| INT8 PTQ (unpruned) | `int8_ptq_int8.tflite` | 165 KB | 470 KB | 0.576 | 0.553 | flash yes, RAM marginal |

Each also has `<name>_int8.cc` / `.h` (the model as a C array) and a
`<name>_float.tflite` reference. `pico_report.csv` has the full numbers,
operator lists and input quantization parameters.

Two things differ from the STM32 artifacts:

1. **These are fully INT8, including the LSTM.** The TFLite converter quantizes
   the LSTM (8-bit weights and activations, 16-bit cell state). The STM32 ONNX
   models keep the LSTM in float32. Accuracy is unchanged within noise, but
   latency on the two boards is therefore not a like-for-like comparison of the
   same arithmetic.
2. **They were not produced by onnx2tf.** onnx2tf 1.28.8 fails on this model's
   ONNX LSTM node. The TFLite files are built from an equivalent Keras graph with
   the trained PyTorch weights copied in (`src/compression/pico_convert.py`). The
   float TFLite models agree with the ONNX INT8 models on 98.6–99.5% of test
   predictions; the full-INT8 TFLite models agree on 87.4–98.6% (lowest for the
   unpruned model, where quantizing the LSTM changes the most predictions).

The unpruned `int8_ptq` model is marginal on RAM: its estimated arena (470 KB)
leaves about 50 KB of the 520 KB SRAM for the stack, the SDK and your own
buffers. Start with `prune70_int8`.

## 2. Model interface

| Tensor | Shape | Type | How to fill it |
|---|---|---|---|
| `wave` | [1, 80000] | int8 | `q = round(x / 0.0078430)` with zero point 0, clamp to [−128, 127]; `x` is the band-passed 16 kHz sample in [−1, 1] |
| `mel` | [1, 128, 157] | int8 | `q = round(m / 0.0039216) − 128`; `m` is the 0..1 scaled log-mel |
| output | [1, 2] | int8 | dequantize with the output tensor's scale and zero point, or just take the argmax (0 = normal, 1 = crackle/wheeze) |

Read the scale and zero point from `input->params` at runtime instead of
hard-coding them; the values above are the same for all three models and are
listed in `pico_report.csv`.

For timing you do not need real audio: fill both inputs with any values.
Latency does not depend on input content.

## 3. Build

1. Install the Pico SDK (2.x, for RP2350) and the Arm GNU toolchain, and check
   that a blink example builds for `PICO_BOARD=pico2`.
2. Get TFLM for the Pico: clone `raspberrypi/pico-tflmicro` next to your project.
   It is a snapshot of TFLM arranged as a Pico SDK library. Confirm it builds for
   `pico2`; if the snapshot predates RP2350 support, regenerate it from
   `tensorflow/tflite-micro` with that repo's `sync_from_upstream` script.
3. Create a project with `main.cpp`, the model's `.cc`/`.h` pair, and a
   `CMakeLists.txt` that links `pico-tflmicro`, `pico_stdlib`, and enables USB
   stdio (`pico_enable_stdio_usb(target 1)`).
4. Register exactly the operators the model uses (the `int8_ops` column of
   `pico_report.csv`). For these models:

```cpp
static tflite::MicroMutableOpResolver<10> resolver;
resolver.AddReshape();
resolver.AddAveragePool2D();
resolver.AddUnidirectionalSequenceLSTM();
resolver.AddReverseV2();
resolver.AddConv2D();
resolver.AddMaxPool2D();
resolver.AddStridedSlice();
resolver.AddConcatenation();
resolver.AddFullyConnected();
```

   If `AllocateTensors()` reports a missing op, add the one it names. If your
   TFLM snapshot has no `ReverseV2` kernel, update the snapshot (it is in
   upstream TFLM).
5. Configure and build:

```
cmake -B build -DPICO_BOARD=pico2 -DPICO_SDK_PATH=<path>
cmake --build build
```

6. Hold BOOTSEL, plug in the board, and copy `build/<target>.uf2` to the drive.

## 4. Timing sketch

```cpp
#include "pico/stdlib.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "prune70_int8_int8.h"

constexpr int kArenaSize = 300 * 1024;          // start high, then shrink (step 5)
alignas(16) static uint8_t arena[kArenaSize];

int main() {
  stdio_init_all();
  sleep_ms(3000);                               // time to open the serial monitor

  const tflite::Model* model = tflite::GetModel(g_prune70_int8_model);
  /* resolver set up as in section 3 */
  static tflite::MicroInterpreter interp(model, resolver, arena, kArenaSize);
  if (interp.AllocateTensors() != kTfLiteOk) { printf("alloc failed\n"); while (1); }
  printf("arena used: %u bytes\n", (unsigned)interp.arena_used_bytes());

  for (int i = 0; i < 2; ++i) {                 // two inputs: wave, mel
    TfLiteTensor* in = interp.input(i);
    for (size_t k = 0; k < in->bytes; ++k) in->data.int8[k] = (int8_t)(k % 61) - 30;
  }
  interp.Invoke();                              // warm-up, not timed

  const int kRuns = 20;
  uint64_t best = UINT64_MAX, total = 0;
  for (int r = 0; r < kRuns; ++r) {
    absolute_time_t t0 = get_absolute_time();
    interp.Invoke();
    uint64_t us = absolute_time_diff_us(t0, get_absolute_time());
    total += us; if (us < best) best = us;
  }
  printf("latency: mean %.1f ms, min %.1f ms over %d runs\n",
         total / 1000.0 / kRuns, best / 1000.0, kRuns);
  while (1) tight_loop_contents();
}
```

Expect a long inference: the LSTM runs 5,000 timesteps in each direction on a
150 MHz core with no NPU. If one `Invoke()` takes more than a few seconds, reduce
`kRuns`.

## 5. What to record

1. **Arena:** the printed `arena used` value is the real RAM figure. Lower
   `kArenaSize` to just above it and confirm `AllocateTensors()` still succeeds.
2. **Flash:** the `.tflite` size, plus the `.uf2`/`.elf` size if you want the
   total including the TFLM runtime.
3. **Latency:** mean of 20 runs after one warm-up, default 150 MHz clock, and
   your build type (`-O2`/Release).

Add rows to `results/compression/measured_latency.csv` with target `pico2`:

```
prune70_int8,pico2,<latency_ms>,<flash_kb>,<arena_kb>,"150 MHz, Release, mean of 20, full-INT8 TFLite"
```

then run `python src/compression/summarize.py`. The energy column for the Pico 2
uses 9.38 mA × 5 V = 46.9 mW (Pico 2 datasheet, Table 2, CoreMark single core),
an estimate for the whole board.

## 6. Optional speed-up

By default TFLM uses portable reference kernels. Building TFLM with CMSIS-NN
optimized kernels (`OPTIMIZED_KERNEL_DIR=cmsis_nn` when generating the TFLM
tree) speeds up the INT8 conv, fully-connected and LSTM kernels on the
Cortex-M33. If you do this, note it in the `notes` column, because it changes
latency substantially.

## 7. Regenerating the TFLite files

```
python src/compression/pico_convert.py export                             # copd-decoder env
conda run -n copd-tflite python src/compression/pico_convert.py convert   # TensorFlow env
python src/compression/pico_convert.py score                              # copd-decoder env
```
