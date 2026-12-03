"""ResNet18: turn GETA's trained models into scored artifacts (main env).

    python src/compression/geta_finalize_resnet.py        # after run_geta_resnet.py

For each results/compression_resnet/geta_{int8,mixed}/resnet_baked.pt:

  1. Slice the channels GETA zeroed. GETA's own construct_subnet() output does
     not run (see geta_log.json), so the channels that are exactly zero in every
     coupled layer are removed with torch-pruning (prune_resnet.slice_zero_channels)
     and the result is checked against the unsliced network.
  2. Put GETA's learned activation clip (q_m_act) in front of every conv / fc as
     an ONNX Clip. It is part of the trained function.
  3. geta_int8: export -> the same ONNX Runtime INT8 quantizer as every other
     method -> score. This is the deployable GETA row.
     geta_mixed: sub-8-bit weights have no MCU kernel, so metrics.json carries
     the fake-quant simulation accuracy with theoretical size/BOPs, and the same
     network forced into an INT8 container is scored in as_int8/.

Every result records GETA's own simulated macro-F1 and the gap to the real file.
"""
import copy
import json
import os
import sys

os.environ.setdefault("COMPRESSION_MODEL", "resnet")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from prune_resnet import resnet_arch, slice_zero_channels  # noqa: E402
import common as C  # noqa: E402
from evaluate import evaluate_artifact, onnx_complexity  # noqa: E402


def with_input_clips(model, bits):
    """Hardtanh(-q_m_act, q_m_act) in front of every layer GETA quantized.
    Exports as ONNX Clip; the 8-bit step d is replaced by the INT8 grid of the
    container."""
    m = copy.deepcopy(model)
    for name, b in bits.items():
        parent_name, _, leaf = name.rpartition(".")
        parent = m.get_submodule(parent_name) if parent_name else m
        q = float(b["q_m_act"])
        setattr(parent, leaf, nn.Sequential(nn.Hardtanh(-q, q), getattr(parent, leaf)))
    return m.eval()


def prepare(name):
    out = C.OUT_ROOT / name
    blob = torch.load(out / "resnet_baked.pt", map_location="cpu", weights_only=False)
    plain = C.new_model()
    plain.load_state_dict(blob["state_dict"])
    sliced, stats, err_noclip = slice_zero_channels(plain.eval())
    arch = resnet_arch(sliced)
    model = with_input_clips(sliced, blob["bits"])
    # Equivalence is checked on the function GETA trained (clips in place) and
    # in float64. Without the clips these weights give logits of order 1e4, so
    # a float32 comparison shows round-off of ~1e-2 although the slicing is exact.
    _, mel, _ = C.get_tensors("val")
    x = mel[:64].unsqueeze(1).double()
    with torch.no_grad():
        ref = with_input_clips(plain, blob["bits"]).double()(x)
        err = float((ref - copy.deepcopy(model).double()(x)).abs().max())
        logit_noclip = float(plain(x.float()).abs().max())
    print(f"[{name}] sliced {stats['groups_removed']}/{stats['groups_total']} channels "
          f"({stats['achieved_group_sparsity']:.1%}); slice-vs-sparse max abs err "
          f"{err:.2e} (float64, clips in place; float32 without clips {err_noclip:.2e}, "
          f"where |logit| reaches {logit_noclip:.3g} vs {float(ref.abs().max()):.3g} with clips)")
    print(f"[{name}] arch {arch}")
    assert err < 1e-6, "sliced subnet differs from GETA's group-sparse model"
    stats["max_abs_logit_without_clips"] = logit_noclip
    stats["max_abs_logit_with_clips"] = float(ref.abs().max())
    torch.save(model, out / "geta_sliced_model.pt")
    with open(out / "sim" / "metrics.json") as f:
        sim = json.load(f)
    with open(out / "geta_log.json") as f:
        log = json.load(f)
    log.update({"slice": stats, "slice_vs_sparse_max_abs_err": err, "arch_after": arch})
    C.write_json(log, out / "geta_log.json")
    info = {"arch": arch, "achieved_group_sparsity": stats["achieved_group_sparsity"],
            "slice_vs_sparse_max_abs_err": err,
            "geta_construct_subnet": log.get("construct_subnet"),
            "geta_simulation_macro_f1": sim["macro_f1"]}
    return out, model, blob["bits"], sim, info


def finalize_int8():
    name = "geta_int8"
    out, model, bits, sim, info = prepare(name)
    fp32 = C.export_onnx(model, out / "resnet_geta_fp32.onnx")
    int8 = out / "resnet_geta_int8.onnx"
    float_ops = C.quantize_int8(fp32, int8)
    evaluate_artifact(name + "_fp32", onnx_path=fp32, out_dir=out / "fp32", extra={
        "method": "GETA weights + learned clips in an FP32 container (no activation "
                  "quantization)", **info})
    res = evaluate_artifact(name, onnx_path=int8, extra={
        "method": "GETA (QASSO) joint structured pruning, 50% group sparsity target, "
                  "bit range locked to 8 -> zeroed channels sliced -> INT8 QDQ ONNX",
        "ops_left_float32": float_ops, **info,
        "note": "GETA's oto.construct_subnet() output does not run; zeroed channels "
                "were sliced with torch-pruning. The export keeps GETA's learned "
                "input clips (ONNX Clip) in front of every conv/fc.",
    })
    print(f"[{name}] GETA simulation macro-F1 {sim['macro_f1']:.4f} vs real INT8 "
          f"{res['macro_f1']:.4f} (gap {res['macro_f1'] - sim['macro_f1']:+.4f})")


def finalize_mixed():
    name = "geta_mixed"
    out, model, bits, sim, info = prepare(name)
    fp32 = C.export_onnx(model, out / "resnet_geta_mixed_fp32container.onnx")
    # ONNX layers come out in module order (20 convs, then fc); check by size.
    comp = onnx_complexity(fp32)
    assert len(comp["layers"]) == len(bits), (len(comp["layers"]), len(bits))
    override = {L["name"]: [b["weight_bits"], b["activation_bits"]]
                for L, b in zip(comp["layers"], bits.values())}
    comp = onnx_complexity(fp32, override)

    res = {k: sim[k] for k in (
        "split", "n", "n_patients", "accuracy", "macro_f1",
        "macro_f1_ci95_patient_bootstrap", "auroc", "sensitivity", "specificity",
        "per_class", "confusion_matrix", "predicted_positive_rate")}
    wb = sorted({b["weight_bits"] for b in bits.values()})
    res = {"name": name, "format": "pytorch fake-quant simulation", **res,
           "artifact": None, "file_size_bytes": None,
           "host_cpu_latency_ms_onnxruntime_1thread": None, **comp,
           "method": "GETA (QASSO) joint structured pruning, 50% group sparsity "
                     "target, weight bits projected 16 -> [4, 8], learned non-linear "
                     "quantizer",
           **info, "geta_learned_bits": bits, "learned_weight_bits": wb,
           "deployable": "no",
           "not_deployable_reason":
               "per-layer sub-8-bit weights from a learned non-linear quantizer; "
               "no MCU INT8 kernel (CMSIS-NN / X-CUBE-AI / Neural-ART) executes "
               "them. Size is theoretical (params x bits / 8); accuracy is GETA's "
               "fake-quant simulation."}
    C.write_json(res, out / "metrics.json")
    # predictions for pairwise comparisons come from the simulation
    import shutil
    shutil.copy(out / "sim" / "predictions_test.csv", out / "predictions_test.csv")
    print(f"[{name}] (sim) macro-F1 {res['macro_f1']:.4f} | weight bits {wb} | "
          f"theoretical weights {res['weight_bytes_dense'] / 1024:.1f} KB | "
          f"FLOPs {res['flops'] / 1e6:.2f}M BOPs {res['bops'] / 1e6:.2f}M")

    int8 = out / "as_int8" / "resnet_geta_mixed_as_int8.onnx"
    int8.parent.mkdir(parents=True, exist_ok=True)
    C.quantize_int8(fp32, int8)
    evaluate_artifact(name + "_as_int8", onnx_path=int8, out_dir=out / "as_int8", extra={
        "method": "GETA-mixed network forced into a standard INT8 QDQ container "
                  "(what would actually be flashed): sub-8-bit weights stored as "
                  "int8, learned input clips kept, activation exponents t dropped",
        **info, "geta_learned_bits": bits})


def main():
    if "--smoke" in sys.argv:
        C.enable_smoke()
    done = 0
    for name, fn in (("geta_int8", finalize_int8), ("geta_mixed", finalize_mixed)):
        if (C.OUT_ROOT / name / "resnet_baked.pt").exists():
            fn()
            done += 1
        else:
            print("skip (no resnet_baked.pt):", name)
    if not done:
        raise SystemExit("no GETA result to finalize")


if __name__ == "__main__":
    main()
