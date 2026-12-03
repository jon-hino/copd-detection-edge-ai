"""ResNet18: Hybrid Compression (prune + QAT in one fine-tuning run) -> INT8.

    python src/compression/run_hybrid_resnet.py               # 60 % global sparsity
    python src/compression/run_hybrid_resnet.py --smoke

Same method as run_hybrid.py (see its docstring for the paper differences):
gradual GLOBAL UNSTRUCTURED magnitude pruning on the AGP cubic schedule, applied
to every conv and fc weight, together with torch.ao.quantization fake-quant
(per-channel symmetric int8 weights, per-tensor affine int8 activations).

ResNet specifics
  * The QAT network is torchvision's quantizable ResNet18 (FloatFunctional
    residual adds), with conv+BN(+ReLU) fused into QAT modules, so here every
    weight-bearing layer is fake-quantized (LEAN's LSTM could not be).
  * After training the masks are made permanent and the weights are copied back
    into a plain ResNet18 (conv weight + its BatchNorm), checked against the QAT
    network with fake-quant switched off, exported to ONNX and converted with
    the same ONNX Runtime INT8 quantizer as every other method.
  * The sparsity is unstructured: tensor shapes do not change, so the INT8 file
    and the FLOPs a dense kernel executes equal plain INT8 PTQ. Only the
    *_sparse_theoretical fields in metrics.json shrink.

Outputs in results/compression_resnet/hybrid_prune_qat/
    sparse_model.pt          plain ResNet18 state_dict (sparse, FP32)
    resnet_hybrid_fp32.onnx, resnet_hybrid_int8.onnx, hybrid_log.json, metrics.json
"""
import argparse
import copy
import os
import warnings

os.environ.setdefault("COMPRESSION_MODEL", "resnet")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.utils.prune as prune  # noqa: E402
import torch.ao.quantization as tq  # noqa: E402

import common as C  # noqa: E402
from evaluate import evaluate_artifact  # noqa: E402
from run_hybrid import agp_sparsity, make_qconfig  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")


def build_qat(base):
    from torchvision.models.quantization import resnet18 as qresnet18
    q = qresnet18(weights=None, quantize=False)
    q.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    q.fc = nn.Linear(q.fc.in_features, 2)
    q.load_state_dict(base.state_dict())
    q.train()
    q.fuse_model(is_qat=True)
    q.qconfig = make_qconfig()
    tq.prepare_qat(q, inplace=True)
    return q


def prunable(q):
    return [(m, "weight") for m in q.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def sparsity(q):
    out, z, n = {}, 0, 0
    for name, m in q.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight
            out[name] = float((w == 0).float().mean())
            z += int((w == 0).sum())
            n += w.numel()
    out["global"] = z / n
    return out


def to_plain(q):
    """Plain ResNet18 carrying the trained sparse weights; masks made permanent."""
    q = copy.deepcopy(q).cpu().eval()
    for mod, name in prunable(q):
        if prune.is_pruned(mod) and hasattr(mod, name + "_orig"):
            prune.remove(mod, name)
    plain = C.new_model()
    with torch.no_grad():
        for name, dst in plain.named_modules():
            if isinstance(dst, nn.Conv2d):
                src = q.get_submodule(name)
                dst.weight.copy_(src.weight)
                bn = name[:-1] + "1" if name.endswith("downsample.0") \
                    else name.replace("conv", "bn")
                plain.get_submodule(bn).load_state_dict(src.bn.state_dict())
            elif isinstance(dst, nn.Linear):
                src = q.get_submodule(name)
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
    plain.eval()
    # the plain network must equal the QAT network with fake-quant switched off
    q.apply(tq.disable_fake_quant)
    q.apply(tq.disable_observer)
    _, mel, _ = C.get_tensors("val")
    x = mel[:16].unsqueeze(1)
    with torch.no_grad():
        err = float((q(x) - plain(x)).abs().max())
    return plain, err


def train_hybrid(target, seed=C.SEED, ramp_epochs=6, hold_epochs=6, n_events=24,
                 lr=1e-4, patience=3, max_steps=None):
    C.set_seed(seed)
    qat = build_qat(C.load_baseline()).to(C.DEVICE)
    steps_per_epoch = max_steps or len(C.make_loader("train"))
    dt = max(ramp_epochs * steps_per_epoch // n_events, 1)
    state = {"s": 0.0}

    def after_step(step):
        if step % dt != 0:
            return
        tgt = agp_sparsity(step, 0, n_events, dt, target)
        if tgt <= state["s"] + 1e-9:
            return
        # global_unstructured prunes a fraction of the *remaining* weights
        amount = (tgt - state["s"]) / (1 - state["s"])
        prune.global_unstructured(prunable(qat), prune.L1Unstructured, amount=amount)
        state["s"] = tgt

    def before_epoch(_):
        qat.apply(tq.enable_observer)

    def eval_model():
        qat.apply(tq.disable_observer)   # validation must not move the quant ranges
        return qat

    history = C.finetune(qat, epochs=ramp_epochs + hold_epochs, lr=lr, patience=patience,
                         after_step=after_step, before_epoch=before_epoch,
                         eval_model=eval_model, select_from_epoch=ramp_epochs,
                         seed=seed, max_steps=max_steps)
    qat.apply(tq.disable_observer)
    sched = {"final_sparsity_target": target, "ramp_epochs": ramp_epochs,
             "hold_epochs": hold_epochs, "pruning_events": n_events,
             "steps_between_events": dt, "schedule": "AGP cubic, s_i=0",
             "sparsity_reached_by_schedule": state["s"]}
    return qat, history, sched


def run(target, tag, seed, smoke=False):
    name = "hybrid_prune_qat" + (f"_{tag}" if tag else "")
    out = C.OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {name} (target sparsity {target:.0%}, seed {seed}) ==", flush=True)

    kw = dict(ramp_epochs=2, hold_epochs=1, n_events=4, max_steps=4) if smoke else {}
    qat, history, sched = train_hybrid(target, seed, **kw)
    layer_sparsity = sparsity(qat)
    print(f"  global sparsity {layer_sparsity['global']:.3f}")
    plain, err = to_plain(qat)
    print(f"  plain-vs-QAT(fake-quant off) max abs err {err:.2e}")
    assert err < 1e-3, "plain ResNet does not reproduce the QAT network"
    torch.save(plain.state_dict(), out / "sparse_model.pt")

    fp32 = C.export_onnx(plain, out / "resnet_hybrid_fp32.onnx")
    int8 = out / "resnet_hybrid_int8.onnx"
    float_ops = C.quantize_int8(fp32, int8)
    C.write_json({"seed": seed, **sched, "layer_sparsity": layer_sparsity,
                  "plain_vs_qat_max_abs_err": err, "history": history},
                 out / "hybrid_log.json")
    evaluate_artifact(name + "_fp32", onnx_path=fp32, out_dir=out / "fp32", extra={
        "method": "Hybrid sparse weights before INT8 conversion (FP32)"})
    return evaluate_artifact(name, onnx_path=int8, extra={
        "method": f"Hybrid Compression: AGP global unstructured magnitude pruning to "
                  f"{target:.0%} + QAT fake-quant in one fine-tuning run -> INT8 QDQ",
        "target_sparsity": target, "layer_sparsity": layer_sparsity,
        "ops_left_float32": float_ops,
        "note": "Unstructured sparsity: tensor shapes are unchanged, so the dense "
                "FLOPs/BOPs/flash an MCU kernel executes equal the INT8 PTQ model. "
                "Only the *_sparse_theoretical fields shrink.",
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default=None, help="Source ResNet run in results/ (e.g. resnet_distilled_combined)")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--sparsity", type=float, default=0.6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.run_name or a.out_dir:
        C.configure_run(a.run_name, a.out_dir)
    if not C.IS_RESNET:
        raise ValueError(f"run_hybrid_resnet.py supports ResNet18 checkpoints only, got '{C.MODEL}'")
    if a.smoke:
        C.enable_smoke()
    run(a.sparsity, a.tag, a.seed, a.smoke)


if __name__ == "__main__":
    main()
