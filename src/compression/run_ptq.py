"""Step 1.1: FP32 reference + INT8 post-training quantization of lean_icbhi.

    python src/compression/run_ptq.py

Outputs
    results/compression/fp32_baseline/{lean_fp32.onnx, metrics.json}
    results/compression/int8_ptq/{lean_int8.onnx, metrics.json}
"""
import common as C
from evaluate import evaluate_artifact


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default=None, help="Source run in results/ (default: COMPRESSION_RUN or model default)")
    ap.add_argument("--out_dir", default=None, help="Output directory (default: results/compression_<run_name>)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.run_name or a.out_dir:
        C.configure_run(a.run_name, a.out_dir)
    if a.smoke:
        C.enable_smoke()
    model = C.load_baseline()
    if C.IS_CNN:   # same weights scored in PyTorch, to show both paths agree
        evaluate_artifact("fp32_baseline_torch", torch_model=model,
                          out_dir=C.OUT_ROOT / "fp32_baseline" / "torch",
                          size_path=C.BASE_DIR / "best_model.pt",
                          extra={"method": "FP32 baseline scored in PyTorch"})

    fp32 = C.export_onnx(model, C.OUT_ROOT / "fp32_baseline" / f"{C.TAG}_fp32.onnx")
    evaluate_artifact("fp32_baseline", onnx_path=fp32, extra={
        "method": f"FP32 {C.BASE_DIR.name} baseline ({C.BASE_DIR.name}/best_model.pt), ONNX",
    })

    int8 = C.OUT_ROOT / "int8_ptq" / f"{C.TAG}_int8.onnx"
    int8.parent.mkdir(parents=True, exist_ok=True)
    float_ops = C.quantize_int8(fp32, int8)
    evaluate_artifact("int8_ptq", onnx_path=int8, extra={
        "method": "ONNX Runtime quantize_static, QDQ, per-channel int8 weights, "
                  "int8 activations, MinMax calibration on 200 class-stratified "
                  "training clips",
        "ops_left_float32": float_ops,
        "note": "All weight-bearing layers are INT8 (all-convolutional model)."
                if C.IS_RESNET else
                "The waveform branch (AveragePool -> Transpose -> LSTM) stays "
                "float32 because ONNX Runtime static quantization does not "
                "support LSTM. It holds 6% of the parameters but 94% of the FLOPs, "
                "so BOPs barely move.",
    })


if __name__ == "__main__":
    main()
