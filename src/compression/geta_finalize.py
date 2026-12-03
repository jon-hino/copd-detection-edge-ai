"""Step 2 (second half): turn GETA's trained models into scored artifacts.

    python src/compression/geta_finalize.py          # main env, after run_geta.py

For each results/compression/geta_{int8,mixed}/lean_baked.pt (a plain-LEAN
state dict whose conv/FC weights already sit on GETA's learned quantization
grid, written by run_geta.py):

  geta_int8   export to ONNX and convert to a real INT8 QDQ model with the same
              ONNX Runtime quantizer as every other method. This is the
              deployable GETA result and the row used in summary.csv.
  geta_mixed  scored at its learned per-layer bit widths. No MCU INT8 kernel
              (CMSIS-NN, X-CUBE-AI, Neural-ART) executes 4-7 bit weights
              produced by a non-linear quantizer, so there is no deployable
              artifact: accuracy comes from the fake-quant simulation
              (sim/metrics.json, produced in the GETA env) and size/BOPs are
              theoretical. For reference the same network is also forced into
              an INT8 container (as_int8/), which is what you would have to
              flash; that throws away the sub-8-bit size advantage.

Both exports keep GETA's learned activation clips (see with_input_clips).
"""
import copy
import json

import torch
import torch.nn as nn

import common as C
from evaluate import evaluate_artifact, onnx_complexity

LAYER_KEY = {"cnn.0": "Conv_0", "fc1": "Gemm_0", "fc2": "Gemm_1", "lstm": "LSTM_0"}


def load_baked(name):
    blob = torch.load(C.OUT_ROOT / name / "lean_baked.pt", map_location="cpu",
                      weights_only=False)
    a = blob["arch"]
    model = C.build_lean(a["conv_channels"], a["lstm_hidden"], a["fc1_units"])
    model.load_state_dict(blob["state_dict"])
    return model.eval(), blob


def with_input_clips(model, bits):
    """Adds GETA's learned activation clip in front of conv / fc1 / fc2.

    GETA quantizes each wrapped layer's input as sign(x)*d*round(min(|x|, q_m)^t/d).
    The clip at q_m is part of the function the weights were trained with (GETA
    initialises q_m from the layer's largest weight, e.g. it clips the 0..1 mel
    input at ~0.47), so a faithful export must keep it. Hardtanh exports as an
    ONNX Clip, which INT8 runtimes fold into the quantization range. The step d
    (5-9 bits) is replaced by the INT8 grid of the container.
    """
    m = copy.deepcopy(model)

    def clip(key):
        q = float(bits[key]["q_m_act"])
        return nn.Hardtanh(-q, q)

    m.cnn[0] = nn.Sequential(clip("cnn.0"), m.cnn[0])
    m.fc1 = nn.Sequential(clip("fc1"), m.fc1)
    m.fc2 = nn.Sequential(clip("fc2"), m.fc2)
    return m.eval()


def finalize_int8():
    name = "geta_int8"
    out = C.OUT_ROOT / name
    model, blob = load_baked(name)
    model = with_input_clips(model, blob["bits"])
    fp32 = C.export_onnx(model, out / "lean_geta_fp32.onnx")
    int8 = out / "lean_geta_int8.onnx"
    float_ops = C.quantize_int8(fp32, int8)
    with open(out / "sim" / "metrics.json") as f:
        sim = json.load(f)
    evaluate_artifact(name, onnx_path=int8, extra={
        "method": "GETA (QASSO) joint structured pruning, 50% group sparsity, bit "
                  "range locked to 8 -> INT8 QDQ ONNX",
        "arch": blob["arch"], "geta_learned_bits": blob["bits"],
        "ops_left_float32": float_ops,
        "geta_simulation_macro_f1": sim["macro_f1"],
        "note": "GETA's oto.construct_subnet() output does not run on this "
                "architecture; the groups GETA zeroed were sliced with prune.py. "
                "GETA cannot prune or quantize the LSTM. The export keeps GETA's "
                "learned input clips (ONNX Clip) in front of conv/fc1/fc2.",
    })


def finalize_mixed():
    name = "geta_mixed"
    out = C.OUT_ROOT / name
    model, blob = load_baked(name)
    bits = blob["bits"]
    with open(out / "sim" / "metrics.json") as f:
        sim = json.load(f)

    # FP32 container holding the mixed-precision weights: used only to count
    # FLOPs/params with the same ONNX counter and to cross-check accuracy.
    model = with_input_clips(model, bits)
    fp32 = C.export_onnx(model, out / "lean_geta_mixed_fp32container.onnx")
    override = {LAYER_KEY[k]: [v["weight_bits"], v["activation_bits"]]
                for k, v in bits.items()}
    comp = onnx_complexity(fp32, override)

    res = {k: sim[k] for k in (
        "split", "n", "n_patients", "accuracy", "macro_f1",
        "macro_f1_ci95_patient_bootstrap", "auroc", "sensitivity", "specificity",
        "per_class", "confusion_matrix", "predicted_positive_rate")}
    res = {"name": name, "format": "pytorch fake-quant simulation", **res,
           "artifact": None, "file_size_bytes": None,
           "host_cpu_latency_ms_onnxruntime_1thread": None, **comp,
           "method": "GETA (QASSO) joint structured pruning, 50% group sparsity, "
                     "weight bits projected 16 -> [4, 8], learned non-linear quantizer",
           "arch": blob["arch"], "geta_learned_bits": bits,
           "deployable": "no",
           "not_deployable_reason":
               "per-layer sub-8-bit weights from a learned non-linear quantizer; "
               "no MCU INT8 kernel (CMSIS-NN / X-CUBE-AI / Neural-ART) executes "
               "them. Size is theoretical (params x bits / 8); accuracy is GETA's "
               "fake-quant simulation."}
    C.write_json(res, out / "metrics.json")
    print(f"[{name}] (sim) macro-F1 {res['macro_f1']:.4f} | params "
          f"{res['params_total']:,} | theoretical weights "
          f"{res['weight_bytes_dense'] / 1024:.1f} KB | FLOPs {res['flops'] / 1e6:.2f}M "
          f"BOPs {res['bops'] / 1e6:.2f}M")

    int8 = out / "as_int8" / "lean_geta_mixed_as_int8.onnx"
    int8.parent.mkdir(parents=True, exist_ok=True)
    C.quantize_int8(fp32, int8)
    evaluate_artifact(name + "_as_int8", onnx_path=int8, out_dir=out / "as_int8", extra={
        "method": "GETA-mixed network forced into a standard INT8 QDQ container "
                  "(what would actually be flashed): 4-6 bit weights stored as int8, "
                  "learned input clips kept, activation exponents t (0.92-1.01) dropped",
        "arch": blob["arch"], "geta_learned_bits": bits,
        "geta_simulation_macro_f1": sim["macro_f1"]})


def main():
    if (C.OUT_ROOT / "geta_int8" / "lean_baked.pt").exists():
        finalize_int8()
    if (C.OUT_ROOT / "geta_mixed" / "lean_baked.pt").exists():
        finalize_mixed()


if __name__ == "__main__":
    main()
