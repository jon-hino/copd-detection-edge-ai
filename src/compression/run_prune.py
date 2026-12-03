"""Step 1.2: sequential structured prune -> fine-tune -> INT8 PTQ.

    python src/compression/run_prune.py                 # 30 / 50 / 70 %
    python src/compression/run_prune.py --ratios 0.5
    python src/compression/run_prune.py --ratios 0.5 --no-lstm   # GETA-matched control

For each ratio: prune channels/units of lean_icbhi (see prune.py), fine-tune on
the train split with early stopping on validation macro-F1, export to ONNX,
apply the same INT8 PTQ as int8_ptq, and score with evaluate.py.

Outputs in results/compression/prune{30,50,70}_int8/
    pruned_model.pt        whole pruned nn.Module (FP32, fine-tuned)
    lean_pruned_fp32.onnx  FP32 export        -> fp32/metrics.json
    lean_pruned_int8.onnx  INT8 QDQ export    -> metrics.json   (the scored result)
    prune_log.json         dropped indices, architecture, fine-tune history
"""
import argparse

import torch

import common as C
from evaluate import evaluate_artifact
from prune import lean_arch, prune_lean


def run(ratio, epochs, lr, patience, prune_lstm=True):
    name = f"prune{int(round(ratio * 100))}{'' if prune_lstm else '_nolstm'}_int8"
    out = C.OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {name} ==")

    base = C.load_baseline()
    model, drop = prune_lean(base, ratio, prune_lstm=prune_lstm)
    arch = lean_arch(model)
    print("  arch", lean_arch(base), "->", arch)

    history = C.finetune(model, epochs=epochs, lr=lr, patience=patience)
    model.cpu()
    torch.save(model, out / "pruned_model.pt")

    fp32 = C.export_onnx(model, out / "lean_pruned_fp32.onnx")
    int8 = out / "lean_pruned_int8.onnx"
    float_ops = C.quantize_int8(fp32, int8)
    C.write_json({"ratio": ratio, "dropped": drop, "arch_before": lean_arch(base),
                  "arch_after": arch, "finetune": {"epochs": epochs, "lr": lr,
                                                   "patience": patience,
                                                   "history": history}},
                 out / "prune_log.json")

    common = {"prune_ratio": ratio, "arch": arch, "lstm_pruned": prune_lstm}
    evaluate_artifact(name + "_fp32", onnx_path=fp32, out_dir=out / "fp32", extra={
        "method": f"structured prune {ratio:.0%} + fine-tune (FP32, before PTQ)",
        **common})
    return evaluate_artifact(name, onnx_path=int8, extra={
        "method": f"structured channel/unit prune {ratio:.0%} (torch-pruning, group-L2 "
                  f"magnitude{'' if prune_lstm else '; conv + fc1 only, LSTM untouched'}) "
                  f"-> fine-tune -> INT8 PTQ (QDQ, per-channel)",
        "ops_left_float32": float_ops, **common})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--no-lstm", action="store_true",
                    help="prune conv + fc1 only (the layers GETA can prune); "
                         "control for the joint-vs-sequential comparison")
    a = ap.parse_args()
    for r in a.ratios:
        run(r, a.epochs, a.lr, a.patience, prune_lstm=not a.no_lstm)


if __name__ == "__main__":
    main()
