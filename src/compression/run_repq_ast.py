"""RepQ-ViT Post-Training Quantization for AST (ASTForAudioClassification).

Implements Scale Reparameterization PTQ (Li et al., ICCV 2023) adapted to
Hugging Face's `ASTForAudioClassification` checkpoints (e.g.,
`results/ast_pretrained_combined/best_model.pt`):

  1. Post-LayerNorm channel-wise calibration -> algebraically reparameterized
     into LayerNorm affine weights and downstream Linear weights/biases
     (`layernorm_before` -> `q_proj/k_proj/v_proj`, `layernorm_after` -> `fc1`,
     `classifier.layernorm` -> `classifier.dense`), leaving per-tensor uniform
     activation quantizers for inference.
  2. Post-Softmax attention probabilities calibrated with LogSqrt2 quantization
     and reparameterized to base-2 (Log2 + parity scale) form.
  3. Per-channel weight quantization and per-tensor activation quantization with
     optional OMSE scale search on a class-stratified calibration subset of
     `train_split.csv`.

Usage (from repository root):
    conda run --no-capture-output -n copd-decoder python -u src/compression/run_repq_ast.py
    conda run --no-capture-output -n copd-decoder python -u src/compression/run_repq_ast.py --presets w8a8 w6a6 w4a4
    conda run --no-capture-output -n copd-decoder python -u src/compression/run_repq_ast.py --presets w8a8 --export_onnx
"""
import argparse
import copy
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_processing.dataset import RespiratoryDataset  # noqa: E402
from models.ast import get_ast  # noqa: E402
from models.ast_pretrained import get_ast_pretrained  # noqa: E402
from models.ssast import get_ssast_tiny, get_ssast_small, get_ssast_base


# ----------------------------------------------------------------------------
# Quantizers
# ----------------------------------------------------------------------------
class UniformQuantizer(nn.Module):
    """Uniform asymmetric/symmetric quantizer with optional OMSE scale search."""

    def __init__(self, n_bits=8, symmetric=False, channel_wise=False,
                 ch_axis=0, mse_search=True):
        super().__init__()
        self.n_bits = n_bits
        self.symmetric = symmetric
        self.channel_wise = channel_wise
        self.ch_axis = ch_axis
        self.mse_search = mse_search
        self.enabled = False
        self.register_buffer("delta", None)
        self.register_buffer("zero_point", None)

    @property
    def qmin(self):
        return -(2 ** (self.n_bits - 1)) if self.symmetric else 0

    @property
    def qmax(self):
        return (2 ** (self.n_bits - 1) - 1) if self.symmetric else (2 ** self.n_bits - 1)

    def _quantize_dequantize(self, x, delta, zero_point):
        if self.channel_wise:
            axis = self.ch_axis % x.dim()
            shape = [1] * x.dim()
            shape[axis] = -1
            delta = delta.view(shape)
            zero_point = zero_point.view(shape)
        x_int = torch.clamp(torch.round(x / delta) + zero_point, self.qmin, self.qmax)
        return (x_int - zero_point) * delta

    def _compute_params(self, x_min, x_max):
        if self.symmetric:
            max_abs = torch.maximum(x_min.abs(), x_max.abs()).clamp(min=1e-8)
            delta = max_abs / float(self.qmax)
            zero_point = torch.zeros_like(delta)
        else:
            span = (x_max - x_min).clamp(min=1e-8)
            delta = span / float(self.qmax - self.qmin)
            zero_point = torch.clamp(torch.round(-x_min / delta), self.qmin, self.qmax)
        return delta, zero_point

    @torch.no_grad()
    def calibrate(self, x):
        x = x.detach().float()
        axis = self.ch_axis % x.dim()
        if self.channel_wise:
            dims = [d for d in range(x.dim()) if d != axis]
            raw_min = x.amin(dim=dims)
            raw_max = x.amax(dim=dims)
        else:
            raw_min = x.min()
            raw_max = x.max()

        best_delta, best_zp = self._compute_params(raw_min, raw_max)

        if self.mse_search and not self.channel_wise:
            best_err = (x - self._quantize_dequantize(x, best_delta, best_zp)).pow(2).mean()
            for ratio in (0.98, 0.95, 0.92, 0.88, 0.84, 0.80):
                if self.symmetric:
                    c_min, c_max = raw_min * ratio, raw_max * ratio
                else:
                    center = 0.5 * (raw_min + raw_max)
                    half = 0.5 * (raw_max - raw_min) * ratio
                    c_min, c_max = center - half, center + half
                d, z = self._compute_params(c_min, c_max)
                err = (x - self._quantize_dequantize(x, d, z)).pow(2).mean()
                if err < best_err:
                    best_err, best_delta, best_zp = err, d, z
        elif self.mse_search and self.channel_wise:
            dims = [d for d in range(x.dim()) if d != axis]
            best_err = (x - self._quantize_dequantize(x, best_delta, best_zp)).pow(2).mean(dim=dims)
            for ratio in (0.98, 0.95, 0.92, 0.88, 0.84):
                if self.symmetric:
                    c_min, c_max = raw_min * ratio, raw_max * ratio
                else:
                    center = 0.5 * (raw_min + raw_max)
                    half = 0.5 * (raw_max - raw_min) * ratio
                    c_min, c_max = center - half, center + half
                d, z = self._compute_params(c_min, c_max)
                err = (x - self._quantize_dequantize(x, d, z)).pow(2).mean(dim=dims)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_delta = torch.where(better, d, best_delta)
                best_zp = torch.where(better, z, best_zp)

        self.delta = best_delta.to(x.device)
        self.zero_point = best_zp.to(x.device)
        self.enabled = True

    def forward(self, x):
        if not self.enabled:
            return x
        return self._quantize_dequantize(x, self.delta, self.zero_point)


class LogSqrt2Quantizer(nn.Module):
    """Post-Softmax LogSqrt2 quantizer reparameterizable to base-2 (Log2 + parity)."""

    def __init__(self, n_bits=8):
        super().__init__()
        self.n_bits = n_bits
        self.enabled = False
        self.reparam_log2 = False
        self.register_buffer("delta", torch.tensor(1.0))

    @torch.no_grad()
    def calibrate(self, x):
        x = x.detach().float()
        best_delta = torch.tensor(1.0, device=x.device)
        best_err = None
        for cand in (1.0, 0.75, 0.5, 0.25):
            d = torch.tensor(cand, device=x.device)
            err = (x - self._quantize(x, d)).pow(2).mean()
            if best_err is None or err < best_err:
                best_err, best_delta = err, d
        self.delta = best_delta
        self.enabled = True

    def _quantize(self, x, delta):
        max_level = 2 ** self.n_bits - 1
        x_pos = x.clamp(min=1e-20)
        k = torch.clamp(torch.round(-2.0 * torch.log2(x_pos / delta)), 0, max_level)
        if self.reparam_log2:
            m = torch.floor(k / 2.0)
            parity = k - 2.0 * m
            inv_sqrt2 = 1.0 / math.sqrt(2.0)
            q = delta * torch.pow(2.0, -m) * torch.where(parity > 0.5, inv_sqrt2, 1.0)
        else:
            q = delta * torch.pow(2.0, -0.5 * k)
        return torch.where(x > 0, q, torch.zeros_like(q))

    def reparameterize(self):
        self.reparam_log2 = True

    def forward(self, x):
        if not self.enabled:
            return x
        return self._quantize(x, self.delta)


# ----------------------------------------------------------------------------
# Quantized AST Modules
# ----------------------------------------------------------------------------
class QuantConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, w_bits: int, a_bits: int):
        super().__init__()
        self.conv = conv
        self.act_quant = UniformQuantizer(a_bits, symmetric=False, channel_wise=False)
        self.weight_quant = UniformQuantizer(w_bits, symmetric=True, channel_wise=True, ch_axis=0)

    def forward(self, x):
        x_q = self.act_quant(x)
        w_q = self.weight_quant(self.conv.weight)
        return F.conv2d(
            x_q, w_q, self.conv.bias,
            stride=self.conv.stride, padding=self.conv.padding,
            dilation=self.conv.dilation, groups=self.conv.groups,
        )


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, w_bits: int, a_bits: int, shared_act_quant=None):
        super().__init__()
        self.linear = linear
        self.act_quant = (
            shared_act_quant
            if shared_act_quant is not None
            else UniformQuantizer(a_bits, symmetric=False, channel_wise=False)
        )
        self.weight_quant = UniformQuantizer(w_bits, symmetric=True, channel_wise=True, ch_axis=0)

    def forward(self, x):
        x_q = self.act_quant(x)
        w_q = self.weight_quant(self.linear.weight)
        return F.linear(x_q, w_q, self.linear.bias)


class QuantASTAttention(nn.Module):
    """Drop-in replacement for transformers' ASTAttention with quantized matmuls & softmax."""

    def __init__(self, orig_attn, w_bits: int, a_bits: int):
        super().__init__()
        self.num_attention_heads = orig_attn.num_attention_heads
        self.head_dim = orig_attn.head_dim
        self.attention_dropout = orig_attn.attention_dropout
        self.scaling = orig_attn.scaling

        # q_proj, k_proj, v_proj share the same layernorm_before input quantizer
        shared_ln_quant = UniformQuantizer(a_bits, symmetric=False, channel_wise=False)
        self.q_proj = QuantLinear(orig_attn.q_proj, w_bits, a_bits, shared_act_quant=shared_ln_quant)
        self.k_proj = QuantLinear(orig_attn.k_proj, w_bits, a_bits, shared_act_quant=shared_ln_quant)
        self.v_proj = QuantLinear(orig_attn.v_proj, w_bits, a_bits, shared_act_quant=shared_ln_quant)
        self.o_proj = QuantLinear(orig_attn.o_proj, w_bits, a_bits)

        self.q_quant = UniformQuantizer(a_bits, symmetric=False, channel_wise=False)
        self.k_quant = UniformQuantizer(a_bits, symmetric=False, channel_wise=False)
        self.v_quant = UniformQuantizer(a_bits, symmetric=False, channel_wise=False)
        self.attn_quant = LogSqrt2Quantizer(a_bits)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q = self.q_quant(self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2))
        k = self.k_quant(self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2))
        v = self.v_quant(self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2))

        attn_weights = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_probs = F.dropout(attn_probs, p=self.attention_dropout, training=self.training)
        attn_probs_q = self.attn_quant(attn_probs)

        attn_output = torch.matmul(attn_probs_q, v).transpose(1, 2).contiguous()
        attn_output = self.o_proj(attn_output.reshape(*input_shape, -1))
        return attn_output, attn_probs


def wrap_ast_for_repq(model, w_bits: int, a_bits: int):
    """Wraps ASTForAudioClassification submodules with RepQ-ViT quantizers."""
    m = copy.deepcopy(model)
    pe = m.audio_spectrogram_transformer.embeddings.patch_embeddings
    pe.projection = QuantConv2d(pe.projection, w_bits, a_bits)

    for layer in m.audio_spectrogram_transformer.layers:
        layer.attention = QuantASTAttention(layer.attention, w_bits, a_bits)
        layer.mlp.fc1 = QuantLinear(layer.mlp.fc1, w_bits, a_bits)
        layer.mlp.fc2 = QuantLinear(layer.mlp.fc2, w_bits, a_bits)

    m.classifier.dense = QuantLinear(m.classifier.dense, w_bits, a_bits)
    return m


# ----------------------------------------------------------------------------
# RepQ-ViT Calibration & Scale Reparameterization
# ----------------------------------------------------------------------------
def _layernorm_linear_pairs(model):
    pairs = []
    for layer in model.audio_spectrogram_transformer.layers:
        pairs.append((
            layer.layernorm_before,
            [layer.attention.q_proj, layer.attention.k_proj, layer.attention.v_proj],
        ))
        pairs.append((layer.layernorm_after, [layer.mlp.fc1]))
    pairs.append((model.classifier.layernorm, [model.classifier.dense]))
    return pairs


@torch.no_grad()
def _reparameterize_layernorm_pair(ln: nn.LayerNorm, linears, x_samples: torch.Tensor,
                                   a_bits: int):
    """Folds per-channel post-LayerNorm scales into LayerNorm & downstream Linears."""
    ch_quant = UniformQuantizer(a_bits, symmetric=False, channel_wise=True, ch_axis=-1)
    ch_quant.calibrate(x_samples)

    s_tilde = ch_quant.delta.clamp(min=1e-8)
    z_tilde = ch_quant.zero_point

    s1 = s_tilde.mean()
    z1 = torch.round(z_tilde.mean()).clamp(0, ch_quant.qmax)
    r1 = s_tilde / s1
    delta_shift = s_tilde * (z_tilde - z1)

    ln.weight.copy_(ln.weight / r1)
    ln.bias.copy_((ln.bias + delta_shift) / r1)

    for q_lin in linears:
        lin = q_lin.linear
        if lin.bias is None:
            lin.bias = nn.Parameter(torch.zeros(lin.out_features, device=lin.weight.device))
        lin.bias.copy_(lin.bias - lin.weight @ delta_shift)
        lin.weight.copy_(lin.weight * r1.unsqueeze(0))

    # Set the shared/downstream activation quantizer to the reparameterized scalar scale
    for q_lin in linears:
        q_lin.act_quant.delta = s1.clone()
        q_lin.act_quant.zero_point = z1.clone()
        q_lin.act_quant.channel_wise = False
        q_lin.act_quant.enabled = True


def _set_all_quant_enabled(model, enabled: bool):
    for mod in model.modules():
        if isinstance(mod, (UniformQuantizer, LogSqrt2Quantizer)):
            mod.enabled = enabled


@torch.no_grad()
def calibrate_repq_ast(qmodel, calib_inputs: torch.Tensor, a_bits: int, device: torch.device):
    """Two-stage RepQ-ViT calibration + LayerNorm/Softmax scale reparameterization."""
    qmodel.to(device).eval()
    calib_inputs = calib_inputs.to(device)

    # Baseline FP32 output before reparameterization (equivalence check)
    _set_all_quant_enabled(qmodel, False)
    ref_logits = qmodel(calib_inputs[:8]).logits

    # Phase 1: Capture FP32 LayerNorm outputs and fold channel-wise scales
    ln_pairs = _layernorm_linear_pairs(qmodel)
    ln_outputs = {}
    hooks = []

    def make_hook(idx):
        def _hook(_mod, _inp, out):
            ln_outputs.setdefault(idx, []).append(out.detach())
        return _hook

    for idx, (ln, _) in enumerate(ln_pairs):
        hooks.append(ln.register_forward_hook(make_hook(idx)))

    for start in range(0, len(calib_inputs), 16):
        qmodel(calib_inputs[start:start + 16])

    for h in hooks:
        h.remove()

    pre_reparam_act_quants = set()
    for idx, (ln, linears) in enumerate(ln_pairs):
        x_cat = torch.cat(ln_outputs[idx], dim=0)
        _reparameterize_layernorm_pair(ln, linears, x_cat, a_bits)
        for q_lin in linears:
            pre_reparam_act_quants.add(q_lin.act_quant)

    # Verify algebraic equivalence of LayerNorm->Linear folding in FP32
    _set_all_quant_enabled(qmodel, False)
    reparam_logits = qmodel(calib_inputs[:8]).logits
    reparam_err = float((ref_logits - reparam_logits).abs().max().item())
    if reparam_err > 1e-3:
        raise RuntimeError(f"LayerNorm reparameterization mismatch: max abs err {reparam_err:.2e}")

    # Phase 2: Calibrate weights (on reparameterized weights) and remaining activations
    for mod in qmodel.modules():
        if isinstance(mod, QuantConv2d):
            mod.weight_quant.calibrate(mod.conv.weight)
        elif isinstance(mod, QuantLinear):
            mod.weight_quant.calibrate(mod.linear.weight)

    act_inputs = {}
    act_hooks = []

    def make_act_hook(quant_mod):
        def _hook(_mod, inp, _out):
            act_inputs.setdefault(quant_mod, []).append(inp[0].detach())
        return _hook

    for mod in qmodel.modules():
        if isinstance(mod, (UniformQuantizer, LogSqrt2Quantizer)):
            if mod in pre_reparam_act_quants:
                mod.enabled = True
                continue
            # Identify activation quantizers (not weight_quant)
            is_weight_q = False
            for parent in qmodel.modules():
                if isinstance(parent, (QuantConv2d, QuantLinear)) and parent.weight_quant is mod:
                    is_weight_q = True
                    break
            if not is_weight_q:
                act_hooks.append(mod.register_forward_hook(make_act_hook(mod)))

    for start in range(0, len(calib_inputs), 16):
        qmodel(calib_inputs[start:start + 16])

    for h in act_hooks:
        h.remove()

    for quant_mod, tensors in act_inputs.items():
        quant_mod.calibrate(torch.cat(tensors, dim=0))

    # Phase 3: Reparameterize LogSqrt2 -> base-2 parity representation
    for mod in qmodel.modules():
        if isinstance(mod, LogSqrt2Quantizer):
            mod.reparameterize()

    _set_all_quant_enabled(qmodel, True)
    return reparam_err


# ----------------------------------------------------------------------------
# Data, Scoring & ONNX Export
# ----------------------------------------------------------------------------
def stratified_calib_indices(train_df: pd.DataFrame, n_calib: int, seed: int):
    labels = train_df["label"].astype(int).to_numpy()
    rng = np.random.default_rng(seed)
    idx = []
    per_class = n_calib // 2
    for c in (0, 1):
        pool = np.flatnonzero(labels == c)
        take = min(per_class, len(pool))
        idx.extend(rng.choice(pool, size=take, replace=False).tolist())
    return sorted(idx)


def patient_bootstrap_macro_f1(y, pred, groups, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    scores = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        scores.append(f1_score(y[idx], pred[idx], average="macro", labels=[0, 1], zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [float(lo), float(hi)]


@torch.no_grad()
def evaluate_ast(model, loader, criterion, device, test_df):
    model.eval()
    total_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []
    t0 = time.perf_counter()

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        logits = model(inputs).logits
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs[:, 1].cpu().tolist())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y = np.asarray(all_labels)
    p = np.asarray(all_preds)
    prob1 = np.asarray(all_probs)
    cm = confusion_matrix(y, p, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])
    groups = test_df["patient_group"].to_numpy()
    ci_lo, ci_hi = patient_bootstrap_macro_f1(y, p, groups)

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": float(accuracy_score(y, p)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y, p, zero_division=0)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)),
        "macro_f1_ci95_patient_bootstrap": [ci_lo, ci_hi],
        "auroc": float(roc_auc_score(y, prob1)) if len(set(all_labels)) == 2 else None,
        "confusion_matrix": cm.tolist(),
        "latency_ms_per_clip": elapsed_ms / len(loader.dataset),
    }
    preds_df = pd.DataFrame({
        "chunk_name": test_df["chunk_name"],
        "patient_group": groups,
        "label": y,
        "pred": p,
        "prob1": prob1,
    })
    return metrics, preds_df


def estimate_quantized_weight_mb(model, w_bits: int):
    quant_params = 0
    fp32_params = 0
    for name, p in model.named_parameters():
        if "weight" in name and (
            ".q_proj." in name or ".k_proj." in name or ".v_proj." in name
            or ".o_proj." in name or ".fc1." in name or ".fc2." in name
            or ".projection." in name or "classifier.dense." in name
        ):
            quant_params += p.numel()
        else:
            fp32_params += p.numel()
    total_bytes = quant_params * (w_bits / 8.0) + fp32_params * 4.0
    return total_bytes / 1e6, quant_params, fp32_params


def export_reparam_onnx_int8(reparam_fp32_model, train_dataset, calib_idx, out_dir: Path):
    """Exports the LayerNorm-reparameterized FP32 AST to ONNX and runs ORT INT8 QDQ."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class LogitsOnly(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_values):
            return self.m(input_values).logits

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_onnx = out_dir / "ast_reparam_fp32.onnx"
    int8_onnx = out_dir / "ast_reparam_int8.onnx"
    wrapper = LogitsOnly(reparam_fp32_model.cpu().eval())
    dummy = torch.zeros(1, 157, 128, dtype=torch.float32)

    torch.onnx.export(
        wrapper, dummy, str(fp32_onnx),
        input_names=["input_values"], output_names=["logits"],
        opset_version=17, dynamo=False, do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(fp32_onnx)))

    class ASTReader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib_idx)

        def get_next(self):
            i = next(self.it, None)
            if i is None:
                return None
            x, _ = train_dataset[i]
            return {"input_values": x.unsqueeze(0).numpy()}

    pre = out_dir / "ast_reparam.pre.onnx"
    quant_pre_process(str(fp32_onnx), str(pre), skip_symbolic_shape=True)
    quantize_static(
        str(pre), str(int8_onnx), ASTReader(),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
    )
    pre.unlink(missing_ok=True)

    # Verify ONNX INT8 executes cleanly on one clip
    sess = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
    x0, _ = train_dataset[calib_idx[0]]
    _ = sess.run(None, {"input_values": x0.unsqueeze(0).numpy()})
    return fp32_onnx, int8_onnx


def parse_preset(name: str):
    m = re.fullmatch(r"w(\d+)a(\d+)", name.lower())
    if not m:
        raise ValueError(f"Invalid preset '{name}': expected format like 'w8a8', 'w6a6', 'w4a4'")
    return int(m.group(1)), int(m.group(2))


def load_ast_run(run_dir: Path):
    with open(run_dir / "config.json") as f:
        config = json.load(f)
    model_name = config["model"]
    if model_name == "ast_pretrained":
        model = get_ast_pretrained()
    elif model_name == "ast":
        model = get_ast()
    elif model_name == "ssast_tiny":
        model = get_ssast_tiny()    
    elif model_name == "ssast_small":
        model = get_ssast_small()
    elif model_name == "ssast_base":
        model = get_ssast_base()


    else:
        raise ValueError(f"Expected an AST run, got model='{model_name}' in {run_dir}")
    state = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return config, model


def main():
    ap = argparse.ArgumentParser(description="RepQ-ViT PTQ for AST checkpoints")
    ap.add_argument("--run_name", default="ast_pretrained_combined")
    ap.add_argument("--presets", nargs="+", default=["w8a8", "w6a6", "w4a4"])
    ap.add_argument("--n_calib", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export_onnx", action="store_true",
                    help="Also export LayerNorm-reparameterized model to ONNX INT8 QDQ")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    run_dir = ROOT / "results" / args.run_name
    out_root = Path(args.out_dir) if args.out_dir else (ROOT / "results" / "compression_ast" / args.run_name)
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Run: {args.run_name}")

    config, base_model = load_ast_run(run_dir)
    train_df = pd.read_csv(run_dir / "train_split.csv", dtype={"patient_id": str})
    test_df = pd.read_csv(run_dir / "test_split.csv", dtype={"patient_id": str})

    # Replicate training-time class weights for loss calculation
    counts = np.bincount(train_df["label"].astype(int), minlength=2)
    weights = torch.tensor(len(train_df) / (2.0 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    ds_model_name = config["model"]
    train_dataset = RespiratoryDataset(train_df, ds_model_name)
    test_dataset = RespiratoryDataset(test_df, ds_model_name)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    calib_idx = stratified_calib_indices(train_df, args.n_calib, args.seed)
    calib_loader = DataLoader(Subset(train_dataset, calib_idx), batch_size=len(calib_idx), shuffle=False)
    calib_inputs, _ = next(iter(calib_loader))

    # 1. FP32 reference evaluation
    base_model = base_model.to(device)
    fp32_metrics, fp32_preds = evaluate_ast(base_model, test_loader, criterion, device, test_df)
    fp32_mb = (run_dir / "best_model.pt").stat().st_size / 1e6
    fp32_dir = out_root / "fp32_baseline"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    with open(fp32_dir / "metrics.json", "w") as f:
        json.dump({**fp32_metrics, "size_mb": fp32_mb}, f, indent=2)
    fp32_preds.to_csv(fp32_dir / "predictions_test.csv", index=False)

    summary_rows = [{
        "preset": "fp32",
        "w_bits": 32,
        "a_bits": 32,
        "macro_f1": fp32_metrics["macro_f1"],
        "delta_macro_f1": 0.0,
        "accuracy": fp32_metrics["accuracy"],
        "auroc": fp32_metrics["auroc"],
        "recall": fp32_metrics["recall"],
        "specificity": fp32_metrics["specificity"],
        "theo_size_mb": fp32_mb,
        "reparam_fp32_max_abs_err": 0.0,
        "latency_ms_per_clip": fp32_metrics["latency_ms_per_clip"],
    }]
    print(f"[fp32] macro-F1={fp32_metrics['macro_f1']:.4f} acc={fp32_metrics['accuracy']:.4f} "
          f"auroc={fp32_metrics['auroc']:.4f} size={fp32_mb:.2f} MB")

    # 2. RepQ-ViT presets
    for preset in args.presets:
        w_bits, a_bits = parse_preset(preset)
        qmodel = wrap_ast_for_repq(base_model.cpu(), w_bits=w_bits, a_bits=a_bits)
        reparam_err = calibrate_repq_ast(qmodel, calib_inputs, a_bits=a_bits, device=device)

        metrics, preds_df = evaluate_ast(qmodel, test_loader, criterion, device, test_df)
        theo_mb, q_params, fp_params = estimate_quantized_weight_mb(base_model, w_bits)
        delta_f1 = metrics["macro_f1"] - fp32_metrics["macro_f1"]

        pdir = out_root / f"repq_{preset}"
        pdir.mkdir(parents=True, exist_ok=True)
        payload = {
            "preset": preset,
            "method": f"RepQ-ViT PTQ (W{w_bits}A{a_bits}, LayerNorm->Linear scale reparam + LogSqrt2->Log2 Softmax)",
            "w_bits": w_bits,
            "a_bits": a_bits,
            "n_calib": len(calib_idx),
            "reparam_fp32_max_abs_err": reparam_err,
            "theoretical_size_mb": theo_mb,
            "quantized_params": q_params,
            "unquantized_params": fp_params,
            "delta_macro_f1_vs_fp32": delta_f1,
            **metrics,
        }
        with open(pdir / "metrics.json", "w") as f:
            json.dump(payload, f, indent=2)
        preds_df.to_csv(pdir / "predictions_test.csv", index=False)

        summary_rows.append({
            "preset": f"repq_{preset}",
            "w_bits": w_bits,
            "a_bits": a_bits,
            "macro_f1": metrics["macro_f1"],
            "delta_macro_f1": delta_f1,
            "accuracy": metrics["accuracy"],
            "auroc": metrics["auroc"],
            "recall": metrics["recall"],
            "specificity": metrics["specificity"],
            "theo_size_mb": theo_mb,
            "reparam_fp32_max_abs_err": reparam_err,
            "latency_ms_per_clip": metrics["latency_ms_per_clip"],
        })
        print(f"[repq_{preset}] macro-F1={metrics['macro_f1']:.4f} ({delta_f1:+.4f}) "
              f"acc={metrics['accuracy']:.4f} auroc={metrics['auroc']:.4f} "
              f"theo_size={theo_mb:.2f} MB | reparam_err={reparam_err:.2e}")

        if args.export_onnx and preset == "w8a8":
            # Rebuild unquantized AST with the LayerNorm-reparameterized weights
            reparam_plain = copy.deepcopy(base_model.cpu())
            q_sd = qmodel.cpu().state_dict()
            plain_sd = reparam_plain.state_dict()
            for k in plain_sd:
                # Map wrapped keys (e.g. .linear.weight / .conv.weight) back to plain AST keys
                if k in q_sd:
                    plain_sd[k] = q_sd[k]
                else:
                    parts = k.rsplit(".", 1)
                    cand_lin = f"{parts[0]}.linear.{parts[1]}"
                    cand_conv = f"{parts[0]}.conv.{parts[1]}"
                    if cand_lin in q_sd:
                        plain_sd[k] = q_sd[cand_lin]
                    elif cand_conv in q_sd:
                        plain_sd[k] = q_sd[cand_conv]
            reparam_plain.load_state_dict(plain_sd)
            fp32_onnx, int8_onnx = export_reparam_onnx_int8(
                reparam_plain, train_dataset, calib_idx, pdir / "onnx"
            )
            print(f"  Exported reparameterized ONNX INT8: {int8_onnx} "
                  f"({int8_onnx.stat().st_size / 1e6:.2f} MB)")

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_root / "repq_summary.csv", index=False)
    print("\nSummary saved to:", out_root / "repq_summary.csv")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
