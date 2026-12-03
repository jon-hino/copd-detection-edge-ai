"""Step 2: GETA (Qu et al., CVPR 2025) joint structured pruning + quantization.

Runs in the separate `copd-geta` conda env (GETA needs torch<=2.4 internals):

    conda run -n copd-geta python src/compression/run_geta.py --config int8
    conda run -n copd-geta python src/compression/run_geta.py --config mixed
    python src/compression/geta_finalize.py            # main env: ONNX/INT8 + scoring

Configs
    mixed  target group sparsity 50 %, weight bits projected 16 -> [4, 8]
           (README / paper setting, learned non-linear quantizer).
    int8   target group sparsity 50 %, bit range locked to 8, linear quantizer.

What GETA can and cannot do on LEAN (all recorded in geta_log.json)
  * model_to_quantize_model only wraps Conv2d and Linear. The BiLSTM (94 % of the
    FLOPs) is neither quantized nor prunable: OTO marks its node group
    unprunable, and GETA's own MAC/BOP counters do not count it at all.
  * OTO cannot trace nn.AdaptiveAvgPool2d((8, 8)) on a 64x78 map, so the model is
    traced with the exact static pooling used for ONNX export.
  * oto.construct_subnet() returns a network that does not run (the conv and fc1
    outputs are sliced, their consumers are not). This reproduces on a minimal
    quantized conv -> flatten -> linear model, so the zeroed groups chosen by
    GETA's QASSO optimizer are sliced out here with prune.apply_plan instead
    (verified equivalent to the group-sparse model below).
"""
import argparse
import copy
import logging
import sys
import time

import torch

import common as C

sys.path.insert(0, str(C.ROOT / "third_party" / "geta"))
from only_train_once import OTO  # noqa: E402
from only_train_once.quantization.quant_layers import (  # noqa: E402
    QuantizationMode, QuantizationType)
from only_train_once.quantization.quant_model import (  # noqa: E402
    get_bitwidth_dict, get_quant_param_dict, model_to_quantize_model)

from evaluate import evaluate_artifact  # noqa: E402
from prune import apply_plan, lean_arch  # noqa: E402

CONFIGS = {
    "mixed": dict(init_bits=16, min_bit=4, max_bit=16, bit_reduction=2,
                  quant_type=QuantizationType.SYMMETRIC_NONLINEAR),
    "int8": dict(init_bits=8, min_bit=8, max_bit=8, bit_reduction=0,
                 quant_type=QuantizationType.SYMMETRIC_LINEAR),
}
QUANT_LAYERS = ("cnn.0", "fc1", "fc2")


def zero_groups(model):
    """Conv channels / fc1 units whose whole group (weights + bias) is zero."""
    conv, fc1 = model.cnn[0], model.fc1
    conv_zero = ((conv.weight.detach().abs().sum(dim=(1, 2, 3)) == 0)
                 & (conv.bias.detach() == 0)).nonzero().flatten().tolist()
    fc1_zero = ((fc1.weight.detach().abs().sum(dim=1) == 0)
                & (fc1.bias.detach() == 0)).nonzero().flatten().tolist()
    return {"conv": conv_zero, "fc1": fc1_zero, "lstm_fwd": [], "lstm_rev": []}


def bit_report(model):
    raw = get_bitwidth_dict(get_quant_param_dict(model))
    rep = {}
    for name in QUANT_LAYERS:
        mod = model.get_submodule(name)
        rep[name] = {
            "weight_bits": int(mod.weight_bit), "activation_bits": int(mod.activation_bit),
            "weight_bits_raw": float(raw[name]["weight"]),
            "activation_bits_raw": float(raw[name].get("activation", 32.0)),
            "d_quant_wt": float(mod.d_quant_wt), "q_m_wt": float(mod.q_m_wt),
            "t_quant_wt": float(getattr(mod, "t_quant_wt", torch.tensor(1.0))),
            # GETA quantizes each layer's INPUT: sign(x) * d * round(min(|x|, q_m)^t / d).
            # The clip at q_m (and the power t) is part of the trained function.
            "d_quant_act": float(mod.d_quant_act), "q_m_act": abs(float(mod.q_m_act)),
            "t_quant_act": float(getattr(mod, "t_quant_act", torch.tensor(1.0))),
        }
    rep["lstm"] = {"weight_bits": 32, "activation_bits": 32,
                   "note": "not quantized: GETA has no LSTM quantizer"}
    return rep


def bake(model):
    """Plain-LEAN state dict whose conv/FC weights sit on GETA's learned grid."""
    arch = lean_arch(model)
    lean = C.build_lean(arch["conv_channels"], arch["lstm_hidden"], arch["fc1_units"])
    lean.lstm.load_state_dict(model.lstm.state_dict())
    with torch.no_grad():
        for dst, name in ((lean.cnn[0], "cnn.0"), (lean.fc1, "fc1"), (lean.fc2, "fc2")):
            src = model.get_submodule(name)
            dst.weight.copy_(src.quantize_weight(src.weight))
            dst.bias.copy_(src.bias)
    return arch, lean.state_dict()


def run(cfg_name, sparsity, proj_epochs, prune_epochs, tune_epochs, lr, lr_quant, seed):
    cfg = CONFIGS[cfg_name]
    name = f"geta_{cfg_name}"
    out = C.OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger().setLevel(logging.WARNING)
    print(f"== {name} ==")
    C.set_seed(seed)
    t_start = time.time()

    model = C.exportable(C.load_baseline())   # static pooling so OTO can trace it
    model = model_to_quantize_model(
        model, num_bits=cfg["init_bits"], quant_type=cfg["quant_type"],
        quant_mode=QuantizationMode.WEIGHT_AND_ACTIVATION)
    model.to(C.DEVICE)
    dummy = tuple(t.to(C.DEVICE) for t in C.example_inputs())
    oto = OTO(model=model, dummy_input=dummy)
    groups = [{"params": g.param_names, "prunable": bool(g.is_prunable)}
              for g in oto._graph.node_groups.values() if g.param_names]
    geta_macs_m = float(oto.compute_macs(in_million=True)["total"])

    spe = len(C.make_loader("train", 16))
    optimizer = oto.geta(
        variant="adam", lr=lr, lr_quant=lr_quant, first_momentum=0.9, weight_decay=0.0,
        target_group_sparsity=sparsity,
        start_projection_step=0, projection_periods=5, projection_steps=proj_epochs * spe,
        start_pruning_step=proj_epochs * spe, pruning_periods=5,
        pruning_steps=prune_epochs * spe,
        bit_reduction=cfg["bit_reduction"],
        min_bit_wt=cfg["min_bit"], max_bit_wt=cfg["max_bit"],
        min_bit_act=cfg["min_bit"], max_bit_act=8,
        log_dir=str(out / "geta_optimizer_logs"),
    )
    total = proj_epochs + prune_epochs + tune_epochs
    history = C.finetune(model, epochs=total, optimizer=optimizer, patience=3,
                         select_from_epoch=proj_epochs + prune_epochs, seed=seed)
    model.cpu().eval()
    trained = copy.deepcopy(model)   # construct_subnet slices `model` in place

    # GETA's own subnet export (kept for the record; see module docstring)
    subnet = {"runs": False, "error": None}
    try:
        oto.construct_subnet(out_dir=str(out / "geta_construct_subnet"))
        comp = torch.load(oto.compressed_model_path, map_location="cpu")
        subnet["shapes"] = {n: list(p.shape) for n, p in comp.named_parameters()
                            if n.endswith("weight") and "lstm" not in n}
        with torch.no_grad():
            comp.eval()(*C.example_inputs())
        subnet["runs"] = True
    except Exception as e:  # noqa: BLE001 - recorded as a finding
        subnet["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("  GETA construct_subnet usable:", subnet["runs"], subnet["error"] or "")

    # Slice the groups GETA zeroed, check it matches the group-sparse model
    model = trained
    drop = zero_groups(model)
    sliced = apply_plan(model, drop)
    wave, mel, _ = C.get_tensors("val")
    with torch.no_grad():
        err = (model(wave[:16], mel[:16]) - sliced(wave[:16], mel[:16])).abs().max().item()
    arch = lean_arch(sliced)
    print(f"  arch {lean_arch(model)} -> {arch} | slice-vs-sparse max abs err {err:.2e}")
    assert err < 1e-4, "sliced subnet differs from GETA's group-sparse model"

    bits = bit_report(sliced)
    print("  learned bits:", {k: (v["weight_bits"], v["activation_bits"]) for k, v in bits.items()})
    torch.save(sliced, out / "geta_quant_model.pt")          # copd-geta env only
    baked_arch, baked_state = bake(sliced)
    torch.save({"arch": baked_arch, "state_dict": baked_state, "bits": bits},
               out / "lean_baked.pt")                         # loadable anywhere

    n_groups = 16 + 128
    C.write_json({
        "config": cfg_name, "seed": seed, "target_group_sparsity": sparsity,
        "quant_type": cfg["quant_type"].value, "init_bits": cfg["init_bits"],
        "bit_range": [cfg["min_bit"], 8 if cfg_name == "mixed" else cfg["max_bit"]],
        "epochs": {"projection": proj_epochs, "pruning": prune_epochs, "tune": tune_epochs},
        "lr": lr, "lr_quant": lr_quant, "node_groups": groups,
        "geta_reported_macs_millions": geta_macs_m,
        "geta_reported_macs_note": "GETA's counter omits the LSTM (47.36 M MACs)",
        "pruned_groups": {"conv": len(drop["conv"]), "fc1": len(drop["fc1"]),
                          "achieved_group_sparsity":
                              (len(drop["conv"]) + len(drop["fc1"])) / n_groups},
        "dropped": drop, "arch_after": arch, "bits": bits,
        "construct_subnet": subnet, "slice_vs_sparse_max_abs_err": err,
        "history": history, "train_minutes": (time.time() - t_start) / 60,
    }, out / "geta_log.json")

    # Paper-style score: GETA's own fake-quant forward at the learned bit widths
    evaluate_artifact(f"{name}_sim", torch_model=copy.deepcopy(sliced),
                      out_dir=out / "sim", extra={
        "method": f"GETA {cfg_name}: QASSO joint structured pruning ({sparsity:.0%} "
                  f"group sparsity) + learned quantization, scored with GETA's own "
                  f"fake-quant forward pass (simulation, not a deployable artifact)",
        "arch": arch, "learned_bits": bits})


def rebake(cfg_name):
    """Re-derives lean_baked.pt / bit report from the saved quant model (no training)."""
    out = C.OUT_ROOT / f"geta_{cfg_name}"
    sliced = torch.load(out / "geta_quant_model.pt", map_location="cpu")
    bits = bit_report(sliced)
    arch, state = bake(sliced)
    torch.save({"arch": arch, "state_dict": state, "bits": bits}, out / "lean_baked.pt")
    import json
    with open(out / "geta_log.json") as f:
        log = json.load(f)
    log["bits"] = bits
    C.write_json(log, out / "geta_log.json")
    print(cfg_name, {k: {kk: round(vv, 4) for kk, vv in v.items() if "act" in kk and kk != "activation_bits_raw"}
                     for k, v in bits.items() if k != "lstm"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebake", action="store_true",
                    help="rewrite lean_baked.pt from geta_quant_model.pt without retraining")
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--sparsity", type=float, default=0.5)
    ap.add_argument("--proj-epochs", type=int, default=4)
    ap.add_argument("--prune-epochs", type=int, default=4)
    ap.add_argument("--tune-epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-quant", type=float, default=1e-3)  # GETA README value
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    if a.rebake:
        return rebake(a.config)
    run(a.config, a.sparsity, a.proj_epochs, a.prune_epochs, a.tune_epochs,
        a.lr, a.lr_quant, a.seed)


if __name__ == "__main__":
    main()
