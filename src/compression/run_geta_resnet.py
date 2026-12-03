"""ResNet18: GETA (QASSO) joint structured pruning + quantization.

Runs in the `copd-geta` env (GETA needs torch<=2.4 internals):

    python src/compression/run_geta_resnet.py --config int8
    python src/compression/run_geta_resnet.py --config mixed     # stretch
    python src/compression/run_geta_resnet.py --config int8 --smoke
    python src/compression/geta_finalize_resnet.py   # main env: slice, ONNX/INT8, score

Same configs and optimizer settings as run_geta.py (LEAN). This script only
trains and records; turning the result into a deployable file happens in
geta_finalize_resnet.py, because GETA's own oto.construct_subnet() is not
relied on (it is still attempted on a copy and the outcome is logged).

Outputs in results/compression_resnet/geta_<config>/
    geta_quant_model.pt   GETA's trained fake-quant module (copd-geta env only)
    resnet_baked.pt       plain-ResNet18 state_dict with every conv/fc weight on
                          GETA's learned grid, plus the learned quantizer values
    sim/metrics.json      GETA's own fake-quant forward, scored by evaluate.py
    geta_log.json
"""
import argparse
import copy
import logging
import os
import sys
import time

os.environ.setdefault("COMPRESSION_MODEL", "resnet")

import torch  # noqa: E402

import common as C  # noqa: E402

sys.path.insert(0, str(C.ROOT / "third_party" / "geta"))
from only_train_once import OTO  # noqa: E402
from only_train_once.quantization.quant_layers import (  # noqa: E402
    QuantizationMode, QuantizationType)
from only_train_once.quantization.quant_model import (  # noqa: E402
    get_bitwidth_dict, get_quant_param_dict, model_to_quantize_model)

from evaluate import evaluate_artifact  # noqa: E402

CONFIGS = {
    "mixed": dict(init_bits=16, min_bit=4, max_bit=16, bit_reduction=2,
                  quant_type=QuantizationType.SYMMETRIC_NONLINEAR),
    "int8": dict(init_bits=8, min_bit=8, max_bit=8, bit_reduction=0,
                 quant_type=QuantizationType.SYMMETRIC_LINEAR),
}


def quant_layers(model):
    return [(n, m) for n, m in model.named_modules() if hasattr(m, "quantize_weight")]


def bit_report(model):
    raw = get_bitwidth_dict(get_quant_param_dict(model))
    rep = {}
    for name, mod in quant_layers(model):
        rep[name] = {
            "weight_bits": int(mod.weight_bit), "activation_bits": int(mod.activation_bit),
            "weight_bits_raw": float(raw[name]["weight"]),
            "activation_bits_raw": float(raw[name].get("activation", 32.0)),
            "d_quant_wt": float(mod.d_quant_wt), "q_m_wt": float(mod.q_m_wt),
            "t_quant_wt": float(getattr(mod, "t_quant_wt", torch.tensor(1.0))),
            # GETA quantizes each layer's INPUT: sign(x) * d * round(min(|x|, q_m)^t / d).
            "d_quant_act": float(mod.d_quant_act), "q_m_act": abs(float(mod.q_m_act)),
            "t_quant_act": float(getattr(mod, "t_quant_act", torch.tensor(1.0))),
        }
    return rep


def bake(model):
    """Plain-ResNet18 state dict whose conv/fc weights sit on GETA's grid."""
    plain = C.new_model()
    sd = model.state_dict()
    plain.load_state_dict({k: sd[k] for k in plain.state_dict()})
    with torch.no_grad():
        for name, src in quant_layers(model):
            plain.get_submodule(name).weight.copy_(src.quantize_weight(src.weight))
    return plain.state_dict()


def zero_filter_counts(model):
    out = {}
    for name, m in quant_layers(model):
        if m.weight.dim() == 4:
            z = int((m.weight.detach().abs().sum(dim=(1, 2, 3)) == 0).sum())
            out[name] = [z, m.weight.shape[0]]
    return out


def try_construct_subnet(oto, model, trained, out):
    """GETA's own subnet export, on `model` (it slices in place). Logged only."""
    res = {"runs": False, "matches_trained_model": False, "error": None}
    x = C.example_inputs()[0]
    try:
        oto.construct_subnet(out_dir=str(out / "geta_construct_subnet"))
        comp = torch.load(oto.compressed_model_path, map_location="cpu")
        res["conv_out_channels"] = {n: int(p.shape[0]) for n, p in comp.named_parameters()
                                    if n.endswith("weight") and p.dim() == 4}
        with torch.no_grad():
            y = comp.eval()(x)
            res["runs"] = True
            err = float((y - trained(x)).abs().max())
        res["max_abs_err_vs_trained"] = err
        res["matches_trained_model"] = err < 1e-3
    except Exception as e:  # noqa: BLE001 - recorded as a finding
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    return res


def run(cfg_name, sparsity, proj_epochs, prune_epochs, tune_epochs, lr, lr_quant, seed,
        max_steps=None):
    cfg = CONFIGS[cfg_name]
    name = f"geta_{cfg_name}"
    out = C.OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger().setLevel(logging.WARNING)
    print(f"== {name} ==", flush=True)
    C.set_seed(seed)
    t_start = time.time()

    model = model_to_quantize_model(
        C.load_baseline(), num_bits=cfg["init_bits"], quant_type=cfg["quant_type"],
        quant_mode=QuantizationMode.WEIGHT_AND_ACTIVATION)
    model.to(C.DEVICE)
    dummy = C.example_inputs(C.DEVICE)[0]
    oto = OTO(model=model, dummy_input=dummy)
    groups = [g for g in oto._graph.node_groups.values() if g.param_names]
    n_prunable = sum(bool(g.is_prunable) for g in groups)
    geta_macs_m = float(oto.compute_macs(in_million=True)["total"])
    print(f"  OTO traced: {len(groups)} node groups with params, {n_prunable} prunable; "
          f"GETA-reported MACs {geta_macs_m:.1f} M", flush=True)

    spe = max_steps or len(C.make_loader("train"))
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
                         select_from_epoch=proj_epochs + prune_epochs, seed=seed,
                         max_steps=max_steps)
    model.cpu().eval()
    trained = copy.deepcopy(model)   # construct_subnet slices `model` in place

    subnet = try_construct_subnet(oto, model, trained, out)
    print("  GETA construct_subnet:", subnet, flush=True)

    bits = bit_report(trained)
    zeros = zero_filter_counts(trained)
    zf, tf = sum(z for z, _ in zeros.values()), sum(t for _, t in zeros.values())
    wb = sorted({v["weight_bits"] for v in bits.values()})
    ab = sorted({v["activation_bits"] for v in bits.values()})
    print(f"  zero conv filters {zf}/{tf}; weight bits {wb}; activation bits {ab}")
    torch.save(trained, out / "geta_quant_model.pt")            # copd-geta env only
    torch.save({"state_dict": bake(trained), "bits": bits},
               out / "resnet_baked.pt")                         # loadable anywhere

    C.write_json({
        "config": cfg_name, "seed": seed, "target_group_sparsity": sparsity,
        "quant_type": cfg["quant_type"].value, "init_bits": cfg["init_bits"],
        "bit_range": [cfg["min_bit"], 8 if cfg_name == "mixed" else cfg["max_bit"]],
        "epochs": {"projection": proj_epochs, "pruning": prune_epochs, "tune": tune_epochs},
        "steps_per_epoch": spe, "lr": lr, "lr_quant": lr_quant,
        "node_groups_with_params": len(groups), "node_groups_prunable": n_prunable,
        "unprunable_groups": [g.param_names for g in groups if not g.is_prunable],
        "geta_reported_macs_millions": geta_macs_m,
        "zero_conv_filters": zeros, "zero_conv_filter_fraction": zf / tf,
        "bits": bits, "construct_subnet": subnet,
        "history": history, "train_minutes": (time.time() - t_start) / 60,
    }, out / "geta_log.json")

    # Paper-style score: GETA's own fake-quant forward at the learned bit widths
    evaluate_artifact(f"{name}_sim", torch_model=copy.deepcopy(trained),
                      out_dir=out / "sim", extra={
        "method": f"GETA {cfg_name}: QASSO joint structured pruning ({sparsity:.0%} "
                  f"group sparsity target) + learned quantization, scored with GETA's "
                  f"own fake-quant forward pass on the unsliced group-sparse network "
                  f"(simulation, not a deployable artifact)",
        "note": "params/FLOPs here are for the unsliced network; see ../metrics.json",
        "learned_bits": bits})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--sparsity", type=float, default=0.5)
    ap.add_argument("--proj-epochs", type=int, default=4)
    ap.add_argument("--prune-epochs", type=int, default=4)
    ap.add_argument("--tune-epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-quant", type=float, default=1e-3)  # GETA README value
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:   # 3 "epochs" of 10 steps so projection and pruning both complete
        C.enable_smoke()
        return run(a.config, a.sparsity, 1, 1, 1, a.lr, a.lr_quant, a.seed, max_steps=10)
    run(a.config, a.sparsity, a.proj_epochs, a.prune_epochs, a.tune_epochs,
        a.lr, a.lr_quant, a.seed)


if __name__ == "__main__":
    main()
