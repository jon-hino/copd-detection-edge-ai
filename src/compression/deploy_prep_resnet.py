"""ResNet18: deployment ONNX files + flash / RAM ESTIMATES for the STM32N6.

    python src/compression/deploy_prep_resnet.py

Writes to results/compression_resnet/deploy/
    stm32n6/<name>.onnx   the scored model, unchanged (ResNet needs no graph
                          surgery: Conv / Relu / MaxPool / Add / GlobalAveragePool
                          / Gemm, plus Clip for GETA)
    val_io.npz            20 test clips + FP32 reference logits
    deploy_report.csv     per-model flash / RAM ESTIMATES and fit checks

ST Edge AI Core is not installed on this machine. flash_weights_kb_est and
ram_peak_kb_est are computed from the ONNX graph by deploy_prep.estimate_memory
(weights as stored; peak live activations under an ideal planner with Q/DQ
fused and ReLU/Clip in place; no runtime, no kernel scratch buffers, no NPU
epoch-controller blobs). They are NOT `stedgeai analyze` output; the two
*_stedgeai_analyze columns are left blank for the real numbers.

The Pico 2 columns are a size check only (4 MB flash, 520 KB SRAM); no TFLite
conversion of the ResNet was attempted.
"""
import os
import shutil
import sys

os.environ.setdefault("COMPRESSION_MODEL", "resnet")

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from deploy_prep import estimate_memory  # noqa: E402


def _models_map():
    t = C.TAG
    return {
        "fp32_baseline": f"fp32_baseline/{t}_fp32.onnx",
        "int8_ptq": f"int8_ptq/{t}_int8.onnx",
        "prune0_int8": f"prune0_int8/{t}_pruned_int8.onnx",
        "prune30_int8": f"prune30_int8/{t}_pruned_int8.onnx",
        "prune50_int8": f"prune50_int8/{t}_pruned_int8.onnx",
        "prune70_int8": f"prune70_int8/{t}_pruned_int8.onnx",
        "geta_int8": f"geta_int8/{t}_geta_int8.onnx",
        "geta_mixed_as_int8": f"geta_mixed/as_int8/{t}_geta_mixed_as_int8.onnx",
        "hybrid_prune_qat": f"hybrid_prune_qat/{t}_hybrid_int8.onnx",
    }


MODELS = _models_map()


def run_onnx(path, x):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"mel": x[i:i + 1]})[0] for i in range(len(x))])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.run_name or a.out_dir:
        C.configure_run(a.run_name, a.out_dir)
    global MODELS
    MODELS = _models_map()
    if a.smoke:
        C.enable_smoke()
    deploy = C.OUT_ROOT / "deploy"
    stm = deploy / "stm32n6"
    stm.mkdir(parents=True, exist_ok=True)
    _, mel, label = C.get_tensors("test")
    rng = np.random.default_rng(C.SEED)
    idx = np.sort(rng.choice(len(label), 20, replace=False))
    x = mel[idx].unsqueeze(1).numpy()

    rows, missing = [], []
    for name, rel in MODELS.items():
        scored = C.OUT_ROOT / rel
        if not scored.exists():
            print("skip (missing):", name)
            missing.append(name)
            continue
        dst = stm / f"{name}.onnx"
        shutil.copyfile(scored, dst)
        model = onnx.load(str(dst))
        onnx.checker.check_model(model)
        mem = estimate_memory(dst)
        mem.pop("ram_extra_kb_if_lstm_sequence_output_allocated", None)
        ops = sorted({n.op_type for n in model.graph.node})
        rows.append({
            "model": name, "artifact": f"deploy/stm32n6/{name}.onnx",
            "file_kb": dst.stat().st_size / 1024, **mem,
            "fits_stm32n6_flash_64mb": mem["flash_weights_kb_est"] < 64 * 1024,
            "fits_stm32n6_sram_4200kb": mem["ram_peak_kb_est"] < 4.2 * 1024,
            "fits_pico2_flash_4mb": mem["flash_weights_kb_est"] < 4 * 1024,
            "fits_pico2_sram_520kb": mem["ram_peak_kb_est"] < 520,
            "flash_kb_stedgeai_analyze": "", "ram_kb_stedgeai_analyze": "",
            "onnx_ops": " ".join(ops),
        })
        print(f"{name:20s} flash~{mem['flash_weights_kb_est']:8.1f} KB  "
              f"RAM~{mem['ram_peak_kb_est']:7.1f} KB (peak at {mem['ram_peak_at']})  "
              f"pico2 flash {'ok' if rows[-1]['fits_pico2_flash_4mb'] else 'NO'} / "
              f"sram {'ok' if rows[-1]['fits_pico2_sram_520kb'] else 'NO'}")

    ref = C.OUT_ROOT / MODELS["fp32_baseline"]
    if ref.exists():
        np.savez(deploy / "val_io.npz", m_inputs_1=x, m_outputs_1=run_onnx(ref, x),
                 labels=label[idx].numpy(), test_indices=idx)
    pd.DataFrame(rows).round(4).to_csv(deploy / "deploy_report.csv", index=False)
    print("wrote", deploy / "deploy_report.csv", "| missing:", missing or "none")
    if not rows:
        raise SystemExit("no model found to prepare")


if __name__ == "__main__":
    main()
