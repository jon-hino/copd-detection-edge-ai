"""Pico 2 (RP2350) path: TFLite models for TensorFlow Lite Micro.

Three stages, because PyTorch and TensorFlow live in different environments:

    python src/compression/pico_convert.py export            # copd-decoder env
    conda run -n copd-tflite python src/compression/pico_convert.py convert
    python src/compression/pico_convert.py score             # copd-decoder env

Why this does not use onnx2tf: onnx2tf 1.28.8 fails on this model's ONNX LSTM
node (bidirectional: "'NoneType' object is not subscriptable" in ops/LSTM.py;
unidirectional: "initial_state ... not compatible with cell.state_size"), with
or without explicit initial states and with or without onnxsim. Its LSTM path
also builds a custom RNN cell that becomes a WHILE loop or a 5000-step unrolled
graph, neither of which suits TFLite Micro. So `convert` rebuilds the same
network in Keras with the trained weights copied in. tf.keras LSTM layers
convert to the fused UNIDIRECTIONAL_SEQUENCE_LSTM op that TFLite Micro (and
CMSIS-NN) implement. `score` checks the result against the ONNX INT8 model.

Outputs: results/compression/deploy/pico2/
    <name>_int8.tflite     full-integer (int8 weights/activations, int8 I/O)
    <name>_float.tflite    float32 reference
    <name>_int8.cc/.h      C array for the Pico SDK build
    pico_report.csv        size, op list, arena estimate, accuracy vs ONNX INT8
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "results" / "compression"
PICO = OUT_ROOT / "deploy" / "pico2"
CACHE = ROOT / "data" / "_compression_cache"

# name -> (pytorch checkpoint relative to results/compression, onnx int8 to compare with)
MODELS = {
    "prune70_int8": ("prune70_int8/pruned_model.pt", "prune70_int8/lean_pruned_int8.onnx"),
    "prune50_int8": ("prune50_int8/pruned_model.pt", "prune50_int8/lean_pruned_int8.onnx"),
    "int8_ptq": ("baseline", "int8_ptq/lean_int8.onnx"),
}
WAVE_LEN, MEL_SHAPE, POOL = 80000, (128, 157), 16


# ----------------------------------------------------------------------------
# Stage 1 (PyTorch env): dump weights and data as .npz
# ----------------------------------------------------------------------------
def stage_export():
    sys.path.insert(0, str(Path(__file__).parent))
    import torch
    import common as C

    PICO.mkdir(parents=True, exist_ok=True)
    for name, (src, _) in MODELS.items():
        model = C.load_baseline() if src == "baseline" else torch.load(
            C.OUT_ROOT / src, map_location="cpu", weights_only=False)
        np.savez(PICO / f"_{name}_weights.npz",
                 **{k: v.numpy() for k, v in model.state_dict().items()})
    wave, mel, label = C.get_tensors("train")
    idx = C.calibration_indices()
    np.savez(CACHE / "pico_calib.npz", wave=wave[idx].numpy(), mel=mel[idx].numpy())
    wave, mel, label = C.get_tensors("test")
    np.savez(CACHE / "pico_test.npz", wave=wave.numpy(), mel=mel.numpy(), label=label.numpy())
    print("exported weights for", list(MODELS), "and calibration/test arrays")


# ----------------------------------------------------------------------------
# Stage 2 (TensorFlow env): Keras rebuild -> TFLite
# ----------------------------------------------------------------------------
def adaptive_bins(n_in, n_out):
    import math
    return [(math.floor(i * n_in / n_out), math.ceil((i + 1) * n_in / n_out))
            for i in range(n_out)]


def build_keras(w):
    """LEAN in Keras (NHWC), weights copied from the PyTorch state dict `w`."""
    import tensorflow as tf
    K = tf.keras
    conv_w = w["cnn.0.weight"]                       # [C, 1, 3, 3]
    C_, H = conv_w.shape[0], w["lstm.weight_hh_l0"].shape[1]
    F = w["fc1.weight"].shape[0]

    wave = K.Input(batch_shape=(1, WAVE_LEN), name="wave")
    mel = K.Input(batch_shape=(1, *MEL_SHAPE), name="mel")

    x = K.layers.Reshape((WAVE_LEN, 1))(wave)
    x = K.layers.AveragePooling1D(POOL, name="wave_pool")(x)          # [1, 5000, 1]
    lstm_f = K.layers.LSTM(H, name="lstm_f")
    lstm_b = K.layers.LSTM(H, go_backwards=True, name="lstm_b")
    hf, hb = lstm_f(x), lstm_b(x)

    c = K.layers.Reshape((*MEL_SHAPE, 1))(mel)
    conv = K.layers.Conv2D(C_, 3, padding="same", activation="relu", name="conv")
    c = conv(c)
    c = K.layers.MaxPooling2D(2)(c)                                    # [1, 64, 78, C]
    c = K.layers.AveragePooling2D((8, 1))(c)                           # [1, 8, 78, C]
    # exact AdaptiveAvgPool2d((8, 8)) along the 78-wide axis (non-uniform bins)
    cols = [K.layers.AveragePooling2D((1, e - s))(c[:, :, s:e, :])
            for s, e in adaptive_bins(c.shape[2], 8)]
    c = K.layers.Concatenate(axis=2)(cols)                             # [1, 8, 8, C]
    c = K.layers.Flatten()(c)                                          # NHWC order
    z = K.layers.Concatenate()([hf, hb, c])
    fc1 = K.layers.Dense(F, activation="relu", name="fc1")
    fc2 = K.layers.Dense(2, name="logits")
    out = fc2(fc1(z))
    model = K.Model([wave, mel], out)

    # PyTorch and Keras LSTMs share the gate order (i, f, g, o)
    for layer, sfx in ((lstm_f, ""), (lstm_b, "_reverse")):
        layer.set_weights([w["lstm.weight_ih_l0" + sfx].T, w["lstm.weight_hh_l0" + sfx].T,
                           w["lstm.bias_ih_l0" + sfx] + w["lstm.bias_hh_l0" + sfx]])
    conv.set_weights([conv_w.transpose(2, 3, 1, 0), w["cnn.0.bias"]])
    # fc1 reads [fwd H | rev H | C*8*8 in CHW order]; Keras flattens HWC
    w1 = w["fc1.weight"]
    cnn_part = w1[:, 2 * H:].reshape(F, C_, 8, 8).transpose(0, 2, 3, 1).reshape(F, -1)
    fc1.set_weights([np.concatenate([w1[:, :2 * H], cnn_part], axis=1).T, w["fc1.bias"]])
    fc2.set_weights([w["fc2.weight"].T, w["fc2.bias"]])
    return model


def arena_estimate(interp):
    """Peak sum of live tensor bytes over the op list (ideal planner, no scratch)."""
    ops = interp._get_ops_details()
    tens = {t["index"]: t for t in interp.get_tensor_details()}
    const = set()
    for t in tens.values():
        try:
            interp.get_tensor(t["index"])
            if t["index"] not in {d["index"] for d in interp.get_input_details()}:
                produced = any(t["index"] in op["outputs"] for op in ops)
                if not produced:
                    const.add(t["index"])
        except ValueError:
            pass
    size = lambda i: int(np.prod(tens[i]["shape"])) * np.dtype(tens[i]["dtype"]).itemsize
    born = {d["index"]: -1 for d in interp.get_input_details()}
    last = {}
    for k, op in enumerate(ops):
        for i in op["inputs"]:
            if i >= 0 and i not in const:
                last[i] = k
        for o in op["outputs"]:
            born.setdefault(o, k)
    for d in interp.get_output_details():
        last[d["index"]] = len(ops)
    peak = 0
    for k in range(len(ops)):
        peak = max(peak, sum(size(i) for i, b in born.items() if b <= k <= last.get(i, b)))
    return peak


def to_c_array(tflite_path, var):
    data = tflite_path.read_bytes()
    lines = [", ".join(f"0x{b:02x}" for b in data[i:i + 12]) for i in range(0, len(data), 12)]
    tflite_path.with_suffix(".cc").write_text(
        f'#include "{tflite_path.stem}.h"\n\nalignas(16) const unsigned char {var}[] = {{\n  '
        + ",\n  ".join(lines) + f"\n}};\nconst unsigned int {var}_len = {len(data)};\n")
    tflite_path.with_suffix(".h").write_text(
        f"#pragma once\nextern const unsigned char {var}[];\nextern const unsigned int {var}_len;\n")


def run_tflite(path, wave, mel):
    import tensorflow as tf
    # reference kernels, no XNNPACK delegate: the op list is what TFLite Micro must register
    it = tf.lite.Interpreter(
        model_path=str(path), num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    ins = {d["name"].split(":")[0].replace("serving_default_", ""): d for d in it.get_input_details()}
    out = it.get_output_details()[0]

    def q(x, d):
        if d["dtype"] == np.float32:
            return x.astype(np.float32)
        s, z = d["quantization"]
        return np.clip(np.round(x / s + z), -128, 127).astype(np.int8)

    logits = []
    for i in range(len(wave)):
        it.set_tensor(ins["wave"]["index"], q(wave[i:i + 1], ins["wave"]))
        it.set_tensor(ins["mel"]["index"], q(mel[i:i + 1], ins["mel"]))
        it.invoke()
        y = it.get_tensor(out["index"])[0]
        if out["dtype"] != np.float32:
            s, z = out["quantization"]
            y = (y.astype(np.float32) - z) * s
        logits.append(y)
    return np.stack(logits), it


def stage_convert():
    import os
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # tf_keras LSTM fuses for TFLite
    import collections
    import tensorflow as tf

    calib = np.load(CACHE / "pico_calib.npz")
    test = np.load(CACHE / "pico_test.npz")
    rows = []
    for name in MODELS:
        w = dict(np.load(PICO / f"_{name}_weights.npz"))
        model = build_keras(w)

        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        f_path = PICO / f"{name}_float.tflite"
        f_path.write_bytes(conv.convert())

        def rep():
            for i in range(len(calib["wave"])):
                yield [calib["wave"][i:i + 1], calib["mel"][i:i + 1]]

        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        q_path = PICO / f"{name}_int8.tflite"
        row = {"model": name}
        try:
            q_path.write_bytes(conv.convert())
        except Exception as e:  # noqa: BLE001 - recorded as a finding
            row["int8_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            q_path = None

        for tag, path in (("float", f_path), ("int8", q_path)):
            if path is None:
                continue
            logits, it = run_tflite(path, test["wave"], test["mel"])
            np.save(PICO / f"_{name}_{tag}_test_logits.npy", logits)
            ops = collections.Counter(d["op_name"] for d in it._get_ops_details())
            row[f"{tag}_file_kb"] = path.stat().st_size / 1024
            row[f"{tag}_arena_kb_est"] = arena_estimate(it) / 1024
            row[f"{tag}_ops"] = " ".join(f"{k}x{v}" for k, v in sorted(ops.items()))
            if tag == "int8":
                row["int8_input_quant"] = json.dumps({
                    d["name"]: [float(d["quantization"][0]), int(d["quantization"][1])]
                    for d in it.get_input_details()})
                to_c_array(path, f"g_{name}_model")
        rows.append(row)
        print(name, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()
                     if "ops" not in k and "quant" not in k})
    with open(PICO / "_convert_rows.json", "w") as f:
        json.dump(rows, f, indent=2)


# ----------------------------------------------------------------------------
# Stage 3 (PyTorch env): score TFLite outputs with the shared metric code
# ----------------------------------------------------------------------------
def stage_score():
    sys.path.insert(0, str(Path(__file__).parent))
    import pandas as pd
    import common as C
    from evaluate import classification_metrics

    with open(PICO / "_convert_rows.json") as f:
        rows = json.load(f)
    df = C.load_split("test")
    groups = df["chunk_name"].str.split("_").str[0].to_numpy()
    y = C.get_tensors("test")[2].numpy()
    for row in rows:
        name = row["model"]
        ref = pd.read_csv(C.OUT_ROOT / name / "predictions_test.csv")["pred"].to_numpy()
        with open(C.OUT_ROOT / name / "metrics.json") as f:
            row["onnx_int8_macro_f1"] = json.load(f)["macro_f1"]
        for tag in ("float", "int8"):
            p = PICO / f"_{name}_{tag}_test_logits.npy"
            if not p.exists():
                continue
            logits = np.load(p)
            e = np.exp(logits - logits.max(1, keepdims=True))
            m = classification_metrics(y, logits.argmax(1), e[:, 1] / e.sum(1), groups)
            row[f"{tag}_macro_f1"] = m["macro_f1"]
            row[f"{tag}_accuracy"] = m["accuracy"]
            row[f"{tag}_agreement_with_onnx_int8"] = float((logits.argmax(1) == ref).mean())
        row["fits_pico2_flash_4mb"] = row.get("int8_file_kb", 1e9) < 4096
        row["fits_pico2_sram_520kb_est"] = row.get("int8_arena_kb_est", 1e9) < 520
    out = pd.DataFrame(rows)
    out.round(4).to_csv(PICO / "pico_report.csv", index=False)
    cols = [c for c in out.columns if "ops" not in c and "quant" not in c]
    print(out[cols].round(3).T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "convert", "score"])
    {"export": stage_export, "convert": stage_convert, "score": stage_score}[ap.parse_args().stage]()
