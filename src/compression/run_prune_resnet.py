"""ResNet18: sequential structured prune -> fine-tune -> INT8 PTQ.

    python src/compression/run_prune_resnet.py                # 0 / 30 / 50 / 70 %
    python src/compression/run_prune_resnet.py --ratios 0.5
    python src/compression/run_prune_resnet.py --smoke        # 3 batches, _smoke/

Ratio 0 is the fine-tune-only control: same recipe, nothing removed.

Outputs in results/compression_resnet/prune{0,30,50,70}_int8/
    pruned_model.pt          whole pruned nn.Module (FP32, fine-tuned)
    resnet_pruned_fp32.onnx  FP32 export       -> fp32/metrics.json
    resnet_pruned_int8.onnx  INT8 QDQ export   -> metrics.json  (the scored result)
    prune_log.json           dropped channels, widths, equivalence error, history
"""
import argparse

import torch

from prune_resnet import prune_resnet, resnet_arch  # sets COMPRESSION_MODEL first
import common as C
from evaluate import evaluate_artifact


def run(ratio, epochs, lr, patience, max_steps=None):
    name = f"prune{int(round(ratio * 100))}_int8"
    out = C.OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {name} ==", flush=True)

    base = C.load_baseline()
    model, dropped, err = prune_resnet(base, ratio)
    arch = resnet_arch(model)
    print("  arch", resnet_arch(base), "->", arch)
    print(f"  pruned-vs-masked-original max abs err {err:.2e}")
    assert err < 1e-3, "pruned network differs from the masked original"

    history = C.finetune(model, epochs=epochs, lr=lr, patience=patience,
                         max_steps=max_steps)
    model.cpu()
    torch.save(model, out / "pruned_model.pt")

    fp32 = C.export_onnx(model, out / f"{C.TAG}_pruned_fp32.onnx")
    int8 = out / f"{C.TAG}_pruned_int8.onnx"
    float_ops = C.quantize_int8(fp32, int8)
    C.write_json({"ratio": ratio, "dropped": dropped,
                  "arch_before": resnet_arch(base), "arch_after": arch,
                  "pruned_vs_masked_original_max_abs_err": err,
                  "finetune": {"epochs": epochs, "lr": lr, "patience": patience,
                               "batch_size": C.BATCH_SIZE, "history": history}},
                 out / "prune_log.json")

    common = {"prune_ratio": ratio, "arch": arch}
    evaluate_artifact(name + "_fp32", onnx_path=fp32, out_dir=out / "fp32", extra={
        "method": f"structured prune {ratio:.0%} + fine-tune (FP32, before PTQ)",
        **common})
    what = (f"structured channel prune {ratio:.0%} per layer (torch-pruning, "
            f"group-L2 magnitude, residual-coupled channels pruned together)"
            if ratio > 0 else "fine-tune only, nothing pruned (control)")
    return evaluate_artifact(name, onnx_path=int8, extra={
        "method": f"{what} -> fine-tune -> INT8 PTQ (QDQ, per-channel)",
        "ops_left_float32": float_ops, **common})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default=None, help="Source CNN run in results/ (e.g. resnet_distilled_combined, efficientat_combined)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.run_name or a.out_dir:
        C.configure_run(a.run_name, a.out_dir)
    if a.smoke:
        C.enable_smoke()
    for r in a.ratios:
        run(r, 1 if a.smoke else a.epochs, a.lr, a.patience, 3 if a.smoke else None)


if __name__ == "__main__":
    main()
