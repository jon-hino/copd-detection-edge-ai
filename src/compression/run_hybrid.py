"""Step 3: Hybrid Compression (Nguyen et al., arXiv:2606.22935) in plain PyTorch.

    python src/compression/run_hybrid.py                      # Hybrid (prune+QAT), 60 %
    python src/compression/run_hybrid.py --sparsity 0.5 --tag s50

One fine-tuning run from results/lean_icbhi/best_model.pt that combines
  1. gradual GLOBAL UNSTRUCTURED magnitude pruning
     (torch.nn.utils.prune.global_unstructured) following the paper's Automated
     Gradual Pruning cubic schedule  s_t = s_f + (s_i - s_f)(1 - (t-t0)/(n*dt))^3
  2. quantization-aware training with torch.ao.quantization fake-quant
     (per-channel symmetric int8 weights, per-tensor affine int8 activations)
then removes the masks, exports to ONNX and converts to INT8 (QDQ).

Honest notes
  * The pruning is unstructured: tensors keep their shape, zeros are stored and
    multiplied like any other weight by dense MCU kernels, so the FLOP/size
    savings are theoretical (see *_sparse_theoretical in metrics.json).
  * torch.ao.quantization cannot QAT an nn.LSTM, and the deployment toolchain
    keeps the LSTM in float32 anyway, so fake-quant covers the conv and FC
    layers (the layers that are INT8 in the artifact). LSTM weights are still
    included in the global pruning.
  * INT8 conversion reuses the ONNX Runtime static quantizer used by every other
    method. Its per-channel symmetric weight scheme is the same one the QAT
    weight fake-quant simulates; activation ranges are re-calibrated.
  * Differences from the paper: it uses NNI (incl. "Model Speedup") and gives no
    hyper-parameters; the task brief asked for plain PyTorch.
"""
import argparse
import warnings

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.ao.nn.qat as nnqat
import torch.ao.quantization as tq

import common as C
from evaluate import evaluate_artifact

warnings.filterwarnings("ignore", message=".*RNN module weights are not part of single.*")
warnings.filterwarnings("ignore", message=".*non-contiguous.*")


def make_qconfig():
    act = tq.FakeQuantize.with_args(
        observer=tq.MovingAverageMinMaxObserver, quant_min=-128, quant_max=127,
        dtype=torch.qint8, qscheme=torch.per_tensor_affine)
    wt = tq.FakeQuantize.with_args(
        observer=tq.MovingAveragePerChannelMinMaxObserver, quant_min=-127,
        quant_max=127, dtype=torch.qint8, qscheme=torch.per_channel_symmetric,
        ch_axis=0)
    return tq.QConfig(activation=act, weight=wt)


class LEANQAT(nn.Module):
    """LEAN with fake-quant on the conv / FC path (same maths as LEAN.forward)."""

    def __init__(self, lean):
        super().__init__()
        qc = make_qconfig()
        self.wave_pool, self.lstm = lean.wave_pool, lean.lstm
        for m in (lean.cnn[0], lean.fc1, lean.fc2):
            m.qconfig = qc
        self.conv = nnqat.Conv2d.from_float(lean.cnn[0])
        self.pool = nn.Sequential(lean.cnn[2], lean.cnn[3])
        self.fc1 = nnqat.Linear.from_float(lean.fc1)
        self.fc2 = nnqat.Linear.from_float(lean.fc2)
        self.q_mel, self.q_conv, self.q_pool = qc.activation(), qc.activation(), qc.activation()
        self.q_cat, self.q_fc1, self.q_out = qc.activation(), qc.activation(), qc.activation()

    def forward(self, wave, mel):
        w = self.wave_pool(wave.unsqueeze(1)).transpose(1, 2)
        _, (h, _) = self.lstm(w)
        lstm_feat = torch.cat((h[-2], h[-1]), dim=1)
        x = self.q_mel(mel.unsqueeze(1))
        x = self.q_conv(torch.relu(self.conv(x)))
        x = self.q_pool(self.pool(x)).flatten(1)
        c = self.q_cat(torch.cat((lstm_feat, x), dim=1))
        y = self.q_fc1(torch.relu(self.fc1(c)))
        return self.q_out(self.fc2(y))

    def prunable(self):
        return [(self.conv, "weight"), (self.fc1, "weight"), (self.fc2, "weight"),
                (self.lstm, "weight_ih_l0"), (self.lstm, "weight_hh_l0"),
                (self.lstm, "weight_ih_l0_reverse"), (self.lstm, "weight_hh_l0_reverse")]

    def sparsity(self):
        out, z, n = {}, 0, 0
        labels = ["conv.weight", "fc1.weight", "fc2.weight", "lstm.weight_ih_l0",
                  "lstm.weight_hh_l0", "lstm.weight_ih_l0_reverse",
                  "lstm.weight_hh_l0_reverse"]
        for key, (mod, name) in zip(labels, self.prunable()):
            w = getattr(mod, name)
            out[key] = float((w == 0).float().mean())
            z += int((w == 0).sum())
            n += w.numel()
        out["global"] = z / n
        return out

    def to_lean(self):
        """Plain LEAN carrying the trained (sparse) weights; masks made permanent."""
        for mod, name in self.prunable():
            if prune.is_pruned(mod) and hasattr(mod, name + "_orig"):
                prune.remove(mod, name)
        lean = C.LEAN()
        lean.lstm.load_state_dict(self.lstm.state_dict())
        with torch.no_grad():
            for dst, src in ((lean.cnn[0], self.conv), (lean.fc1, self.fc1),
                             (lean.fc2, self.fc2)):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        return lean.cpu().eval()


def agp_sparsity(step, t0, n, dt, s_f, s_i=0.0):
    """Zhu & Gupta cubic schedule, evaluated at pruning events (every dt steps)."""
    k = min(max((step - t0) // dt, 0), n)
    return s_f + (s_i - s_f) * (1 - k / n) ** 3


def train_hybrid(sparsity, seed=C.SEED, ramp_epochs=6, hold_epochs=6, n_events=24,
                 lr=1e-4, patience=3, log=print, train_idx=None):
    """Returns (LEANQAT model, history, schedule dict)."""
    C.set_seed(seed)
    qat = LEANQAT(C.load_baseline()).to(C.DEVICE)
    n_train = len(train_idx) if train_idx is not None else len(C.load_split("train"))
    steps_per_epoch = -(-n_train // 16)
    dt = max(ramp_epochs * steps_per_epoch // n_events, 1)
    state = {"s": 0.0}

    def after_step(step):
        if step % dt != 0:
            return
        target = agp_sparsity(step, 0, n_events, dt, sparsity)
        if target <= state["s"] + 1e-9:
            return
        # global_unstructured prunes a fraction of the *remaining* weights
        amount = (target - state["s"]) / (1 - state["s"])
        prune.global_unstructured(qat.prunable(), prune.L1Unstructured, amount=amount)
        state["s"] = target

    def before_epoch(_):
        qat.apply(tq.enable_observer)

    def eval_model():
        qat.apply(tq.disable_observer)  # validation must not move the quant ranges
        return qat

    history = C.finetune(qat, epochs=ramp_epochs + hold_epochs, lr=lr, patience=patience,
                         after_step=after_step, before_epoch=before_epoch,
                         eval_model=eval_model, select_from_epoch=ramp_epochs,
                         seed=seed, log=log, train_subset=train_idx)
    qat.apply(tq.disable_observer)
    sched = {"final_sparsity_target": sparsity, "ramp_epochs": ramp_epochs,
             "hold_epochs": hold_epochs, "pruning_events": n_events,
             "steps_between_events": dt, "schedule": "AGP cubic, s_i=0"}
    return qat, history, sched


def run(sparsity, tag, seed):
    name = "hybrid_prune_qat" + (f"_{tag}" if tag else "")
    out = C.OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {name} (target sparsity {sparsity:.0%}, seed {seed}) ==")

    qat, history, sched = train_hybrid(sparsity, seed)
    layer_sparsity = qat.sparsity()
    print("  sparsity", {k: round(v, 3) for k, v in layer_sparsity.items()})
    lean = qat.to_lean()
    torch.save(lean.state_dict(), out / "sparse_model.pt")

    fp32 = C.export_onnx(lean, out / "lean_hybrid_fp32.onnx")
    int8 = out / "lean_hybrid_int8.onnx"
    float_ops = C.quantize_int8(fp32, int8)
    C.write_json({"seed": seed, **sched, "layer_sparsity": layer_sparsity,
                  "history": history}, out / "hybrid_log.json")
    return evaluate_artifact(name, onnx_path=int8, extra={
        "method": f"Hybrid Compression: AGP global unstructured magnitude pruning to "
                  f"{sparsity:.0%} + QAT fake-quant in one fine-tuning run -> INT8 QDQ",
        "target_sparsity": sparsity, "layer_sparsity": layer_sparsity,
        "ops_left_float32": float_ops,
        "note": "Unstructured sparsity: tensor shapes are unchanged, so the dense "
                "FLOPs/BOPs/flash an MCU kernel executes equal the INT8 PTQ model. "
                "Only the *_sparse_theoretical fields shrink.",
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsity", type=float, default=0.6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    run(a.sparsity, a.tag, a.seed)


if __name__ == "__main__":
    main()
