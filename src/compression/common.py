"""Shared helpers for the compression benchmark (lean_icbhi or resnet_icbhi).

The model under test is chosen by the COMPRESSION_MODEL environment variable
("lean", the default, or "resnet"); the *_resnet.py scripts set it themselves.
A batch is always (*inputs, label): LEAN takes (wave, mel), ResNet18 takes one
input x = mel.unsqueeze(1), shape [B, 1, 128, 157].

Everything here reuses the existing pipeline (src/data_processing/dataset.py,
src/training/train.py, src/models/lean.py). Nothing in the baseline code or
results is modified.

Run all compression scripts from the repository root, e.g.
    python src/compression/run_ptq.py
"""
import copy
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))  # appended so src/compression modules win

from data_processing.dataset import RespiratoryDataset  # noqa: E402
from models.efficientat import get_efficientat  # noqa: E402
from models.lean import LEAN  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_DIR = ROOT / "data" / "_compression_cache"

WAVE_LEN = 80000          # 5 s @ 16 kHz
MEL_SHAPE = (128, 157)    # n_mels x frames
SEED = 42

MODEL = "lean"
IS_RESNET = False
IS_CNN = False
BASE_DIR = ROOT / "results" / "lean_icbhi"
OUT_ROOT = ROOT / "results" / "compression"
TAG = "lean"
INPUT_NAMES = ["wave", "mel"]
BATCH_SIZE = 16


def configure_run(run_name=None, out_dir=None, model=None):
    """Configures BASE_DIR, OUT_ROOT, and model-family globals for any run.

    When `run_name` is omitted, falls back to `COMPRESSION_RUN` or the legacy
    `COMPRESSION_MODEL` ('lean' | 'resnet' | 'efficientat') defaults.
    """
    global MODEL, IS_RESNET, IS_CNN, BASE_DIR, OUT_ROOT, TAG, INPUT_NAMES, BATCH_SIZE

    run_name = run_name or os.environ.get("COMPRESSION_RUN")
    out_dir = out_dir or os.environ.get("COMPRESSION_OUT")

    if run_name:
        BASE_DIR = ROOT / "results" / run_name
        with open(BASE_DIR / "config.json") as f:
            cfg = json.load(f)
        MODEL = (model or cfg["model"]).lower()
        default_out = (
            "compression_resnet" if run_name == "resnet_icbhi"
            else ("compression" if run_name == "lean_icbhi" else f"compression_{run_name}")
        )
    else:
        MODEL = (model or os.environ.get("COMPRESSION_MODEL", "lean")).lower()
        default_runs = {
            "lean": ("lean_icbhi", "compression"),
            "resnet": ("resnet_icbhi", "compression_resnet"),
            "efficientat": ("efficientat_icbhi", "compression_efficientat"),
        }
        assert MODEL in default_runs, MODEL
        base_name, default_out = default_runs[MODEL]
        BASE_DIR = ROOT / "results" / base_name

    assert MODEL in ("lean", "resnet", "efficientat"), MODEL
    IS_RESNET = MODEL == "resnet"
    IS_CNN = MODEL in ("resnet", "efficientat")
    if out_dir:
        p = Path(out_dir)
        OUT_ROOT = p if p.is_absolute() else (ROOT / "results" / p if len(p.parts) == 1 else ROOT / p)
    else:
        OUT_ROOT = ROOT / "results" / default_out
    TAG = MODEL
    INPUT_NAMES = ["mel"] if IS_CNN else ["wave", "mel"]
    BATCH_SIZE = 32 if IS_CNN else 16


configure_run()


def enable_smoke():
    """Redirects every output to <OUT_ROOT>/_smoke (tiny end-to-end test runs)."""
    global OUT_ROOT
    if OUT_ROOT.name != "_smoke":
        OUT_ROOT = OUT_ROOT / "_smoke"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Data (existing RespiratoryDataset, cached in RAM so fine-tuning is fast)
# ----------------------------------------------------------------------------
def load_split(split):
    """Returns the lean_icbhi split dataframe ('train' | 'val' | 'test')."""
    df = pd.read_csv(BASE_DIR / f"{split}_split.csv", dtype={"patient_id": str})
    # data_dir is stored relative to the repo root with Windows separators
    df["data_dir"] = df["data_dir"].map(
        lambda p: str(ROOT / Path(str(p).replace("\\", "/")))
    )
    return df


def get_tensors(split):
    """(wave [N,80000 or 0], mel [N,128,157], label [N]) float32/float32/int64 on CPU."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = load_split(split)
    cfg = baseline_config()
    ds_name = cfg.get("dataset", "icbhi")
    seed = cfg.get("seed", SEED)
    is_legacy_icbhi = ds_name == "icbhi" and seed == SEED
    cache_name = (
        f"lean_icbhi_{split}.pt" if is_legacy_icbhi
        else f"{ds_name}_seed{seed}_{'cnn' if IS_CNN else 'lean'}_{split}.pt"
    )
    cache = CACHE_DIR / cache_name
    head = df["chunk_name"].head(5).tolist()
    tail = df["chunk_name"].tail(5).tolist()
    if cache.exists():
        blob = torch.load(cache, weights_only=True)
        head_ok = ("head" not in blob) or (blob["head"] == head and blob["tail"] == tail)
        if blob["n"] == len(df) and head_ok:
            return blob["wave"], blob["mel"], blob["label"]
    if IS_RESNET and is_legacy_icbhi and cache_name.startswith("lean_icbhi_"):
        raise RuntimeError(f"{cache} missing or stale; build it once with the LEAN "
                           "benchmark (python src/compression/evaluate.py --selftest)")

    ds = RespiratoryDataset(df, "lean" if MODEL == "lean" else MODEL)
    waves, mels, labels = [], [], []
    for i in range(len(ds)):
        if MODEL == "lean":
            w, m, y = ds[i]
            waves.append(w)
            mels.append(m)
            labels.append(y)
        else:
            x, y = ds[i]
            mels.append(x.squeeze(0))
            labels.append(y)
    wave = torch.stack(waves) if MODEL == "lean" else torch.zeros((len(df), 0), dtype=torch.float32)
    mel, label = torch.stack(mels), torch.stack(labels)
    torch.save({"n": len(df), "head": head, "tail": tail,
                "wave": wave, "mel": mel, "label": label}, cache)
    return wave, mel, label


def check_split_matches_cache():
    """Asserts every cached label equals this model's split CSV label."""
    for split in ("train", "val", "test"):
        _, _, label = get_tensors(split)
        want = load_split(split)["label"].to_numpy()
        assert len(want) == len(label) and (label.numpy() == want).all(), split
    return True


def model_inputs(wave, mel):
    """Tuple of model inputs for this profile from the cached tensors."""
    return (mel.unsqueeze(1),) if IS_CNN else (wave, mel)


class _TensorBatches:
    """Minimal loader yielding (wave, mel, label) batches already on `device`.

    Exposes `.dataset` with a length so src/train.py's train_epoch/evaluate work.
    """

    def __init__(self, split, batch_size, shuffle, device=DEVICE, seed=SEED, subset=None):
        tensors = get_tensors(split)
        if subset is not None:  # row indices into the split (e.g. a patient subset)
            idx = torch.as_tensor(subset, dtype=torch.long)
            tensors = tuple(t[idx] for t in tensors)
        wave, mel, label = tensors
        self.inputs = tuple(t.to(device) for t in model_inputs(wave, mel))
        self.label = label.to(device)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dataset = range(len(self.label))
        self._gen = torch.Generator().manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.label) / self.batch_size)

    def __iter__(self):
        n = len(self.label)
        idx = torch.randperm(n, generator=self._gen) if self.shuffle else torch.arange(n)
        idx = idx.to(self.label.device)
        for s in range(0, n, self.batch_size):
            b = idx[s:s + self.batch_size]
            yield (*(t[b] for t in self.inputs), self.label[b])


def make_loader(split, batch_size=None, shuffle=False, device=DEVICE, seed=SEED, subset=None):
    return _TensorBatches(split, batch_size or BATCH_SIZE, shuffle, device, seed, subset)


def class_weights(device=DEVICE):
    """Same inverse-frequency class weights as src/train.py (train split only)."""
    counts = np.bincount(load_split("train")["label"].astype(int), minlength=2)
    w = counts.sum() / (2.0 * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def new_model():
    """Untrained network of this profile (weights are loaded by the caller)."""
    if IS_RESNET:
        import torchvision
        m = torchvision.models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m   # same architecture as models.resnet.get_resnet18_pretrained()
    if MODEL == "efficientat":
        return get_efficientat()
    return LEAN()


def fold_bn(model):
    """Deep copy with every Conv2d+BatchNorm2d pair fused into one biased Conv2d
    (what ONNX export does), so the PyTorch and ONNX counters see the same layers."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    m = copy.deepcopy(model).cpu().eval()

    def fuse(parent, conv_name, bn_name):
        conv, bn = getattr(parent, conv_name, None), getattr(parent, bn_name, None)
        if type(conv) is nn.Conv2d and type(bn) is nn.BatchNorm2d:
            setattr(parent, conv_name, fuse_conv_bn_eval(conv, bn))
            setattr(parent, bn_name, nn.Identity())

    for mod in list(m.modules()):
        fuse(mod, "conv1", "bn1")
        fuse(mod, "conv2", "bn2")
        ds = getattr(mod, "downsample", None)
        if isinstance(ds, nn.Sequential) and len(ds) == 2:
            fuse(ds, "0", "1")
        if isinstance(mod, nn.Sequential):
            for idx in range(len(mod) - 1):
                if type(mod[idx]) is nn.Conv2d and type(mod[idx + 1]) is nn.BatchNorm2d:
                    mod[idx] = fuse_conv_bn_eval(mod[idx], mod[idx + 1])
                    mod[idx + 1] = nn.Identity()
    return m


def load_baseline(device="cpu"):
    """The baseline best checkpoint of this profile. Every method starts here."""
    model = new_model()
    model.load_state_dict(
        torch.load(BASE_DIR / "best_model.pt", map_location="cpu", weights_only=True)
    )
    return model.to(device).eval()


def build_lean(conv_channels=16, lstm_hidden=32, fc1_units=128):
    """LEAN with non-default layer widths (for structurally pruned checkpoints).

    LEAN.forward does not hard-code sizes, so swapping the layers is enough.
    """
    m = LEAN()
    m.cnn[0] = nn.Conv2d(1, conv_channels, kernel_size=3, stride=1, padding=1)
    m.lstm = nn.LSTM(input_size=1, hidden_size=lstm_hidden, num_layers=1,
                     batch_first=True, bidirectional=True)
    m.fc1 = nn.Linear(2 * lstm_hidden + conv_channels * 8 * 8, fc1_units)
    m.fc2 = nn.Linear(fc1_units, 2)
    return m.eval()


def baseline_config():
    with open(BASE_DIR / "config.json") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# Fine-tuning loop (mirrors src/train.py: class-weighted CE, AdamW, early stop
# on validation macro-F1). `after_step` lets pruning/QAT schedules hook in.
# ----------------------------------------------------------------------------
def finetune(model, epochs=8, lr=1e-4, patience=3, batch_size=None, optimizer=None,
             after_step=None, before_epoch=None, select_from_epoch=0, log=print,
             seed=SEED, eval_model=None, train_subset=None, max_steps=None):
    """Fine-tunes in place and restores the best-val-macro-F1 weights.

    select_from_epoch: epochs before this index are never selected as "best"
        (used when a sparsity/bit-width schedule is still ramping).
    eval_model: optional callable returning the module to validate (default: model).
    train_subset: optional row indices of the train split to train on.
    max_steps: stop each epoch after this many batches (smoke tests only).
    Returns the per-epoch history list.
    """
    from training.train import evaluate as val_evaluate  # existing validation routine

    set_seed(seed)
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights())
    if optimizer is None:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr)
    train_loader = make_loader("train", batch_size, shuffle=True, seed=seed,
                               subset=train_subset)
    val_loader = make_loader("val", 64)

    best_f1, best_state, bad, history, step = -1.0, None, 0, [], 0
    for epoch in range(epochs):
        if before_epoch is not None:
            before_epoch(epoch)
        model.train()
        total = 0.0
        for i, (*inputs, labels) in enumerate(train_loader):
            if max_steps is not None and i >= max_steps:
                break
            optimizer.zero_grad()
            loss = criterion(model(*inputs), labels)
            loss.backward()
            optimizer.step()
            step += 1
            if after_step is not None:
                after_step(step)
            total += loss.item() * labels.size(0)
        m = eval_model() if eval_model is not None else model
        val = val_evaluate(m, val_loader, criterion, DEVICE)
        row = {"epoch": epoch + 1, "train_loss": total / len(train_loader.dataset),
               "val_loss": val["loss"], "val_acc": val["accuracy"],
               "val_macro_f1": val["macro_f1"]}
        history.append(row)
        log(f"  epoch {epoch + 1}/{epochs} train_loss {row['train_loss']:.4f} "
            f"val_loss {val['loss']:.4f} val_macro_f1 {val['macro_f1']:.4f}")
        if epoch < select_from_epoch:
            continue
        if val["macro_f1"] > best_f1:
            best_f1, bad = val["macro_f1"], 0
            best_state = copy.deepcopy(model.state_dict())
            row["selected"] = True
        else:
            bad += 1
            if bad >= patience:
                log("  early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return history


# ----------------------------------------------------------------------------
# ONNX export
# ----------------------------------------------------------------------------
class StaticAdaptiveAvgPool2d(nn.Module):
    """Exact, export-friendly replacement for nn.AdaptiveAvgPool2d on a fixed
    input size.

    LEAN applies AdaptiveAvgPool2d((8, 8)) to a 64x78 map. 78 is not a multiple
    of 8, so PyTorch uses overlapping bins of width 10/11, which ONNX cannot
    express as one AveragePool (the exporter refuses). This module reproduces
    PyTorch's bin edges (start=floor(i*In/Out), end=ceil((i+1)*In/Out)) with
    Slice + ReduceMean + Concat, which is numerically identical.
    """

    def __init__(self, in_hw, out_hw):
        super().__init__()
        self.in_hw, self.out_hw = tuple(in_hw), tuple(out_hw)

    @staticmethod
    def _bins(n_in, n_out):
        return [(math.floor(i * n_in / n_out), math.ceil((i + 1) * n_in / n_out))
                for i in range(n_out)]

    def _pool_axis(self, x, axis, n_in, n_out):
        if n_in % n_out == 0:
            k = n_in // n_out
            kernel = (k, 1) if axis == 2 else (1, k)
            return nn.functional.avg_pool2d(x, kernel, kernel)
        parts = []
        for s, e in self._bins(n_in, n_out):
            sl = x[:, :, s:e, :] if axis == 2 else x[:, :, :, s:e]
            parts.append(sl.mean(dim=axis, keepdim=True))
        return torch.cat(parts, dim=axis)

    def forward(self, x):
        x = self._pool_axis(x, 2, self.in_hw[0], self.out_hw[0])
        return self._pool_axis(x, 3, self.in_hw[1], self.out_hw[1])


def exportable(model):
    """Deep copy of a LEAN-shaped model with the adaptive pool made static.
    (ResNet's AdaptiveAvgPool2d(1) exports as GlobalAveragePool; nothing to do.)"""
    m = copy.deepcopy(model).cpu().eval()
    if not hasattr(m, "cnn"):
        return m
    pool_in = (MEL_SHAPE[0] // 2, MEL_SHAPE[1] // 2)  # after MaxPool2d(2)
    for i, layer in enumerate(m.cnn):
        if isinstance(layer, nn.AdaptiveAvgPool2d):
            m.cnn[i] = StaticAdaptiveAvgPool2d(pool_in, layer.output_size)
    return m


def example_inputs(device="cpu"):
    g = torch.Generator().manual_seed(0)
    wave = (torch.randn(1, WAVE_LEN, generator=g) * 0.05).to(device)
    mel = torch.rand(1, *MEL_SHAPE, generator=g).to(device)
    return model_inputs(wave, mel)


def export_onnx(model, path, opset=17, check=True):
    """Exports a LEAN-shaped model to a static batch-1 FP32 ONNX file.

    Inputs: wave [1, 80000] float32, mel [1, 128, 157] float32 (already scaled
    to 0..1 exactly as RespiratoryDataset does). Output: logits [1, 2].
    """
    import warnings
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = exportable(model)
    inputs = example_inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            m, inputs, str(path), input_names=INPUT_NAMES,
            output_names=["logits"], opset_version=opset, dynamo=False,
            do_constant_folding=True,
        )
    # Fold the dynamic-shape scaffolding the exporter emits around the LSTM
    # initial state, leaving a static graph MCU converters can ingest.
    import onnx
    import onnxsim
    simplified, ok = onnxsim.simplify(onnx.load(str(path)))
    if not ok:
        raise RuntimeError("onnxsim could not validate the simplified model")
    onnx.save(simplified, str(path))
    if check:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = copy.deepcopy(model).cpu().eval()(*inputs).numpy()
        got = sess.run(None, {k: v.numpy() for k, v in zip(INPUT_NAMES, inputs)})[0]
        err = float(np.abs(ref - got).max())
        if err > 1e-3:
            raise RuntimeError(f"ONNX export mismatch vs PyTorch: max abs err {err}")
    return path


# ----------------------------------------------------------------------------
# INT8 post-training quantization (ONNX Runtime, QDQ, per-channel)
# ----------------------------------------------------------------------------
def calibration_indices(n=200, seed=SEED):
    """Class-stratified random sample of training clips for calibration."""
    labels = load_split("train")["label"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = []
    for c in (0, 1):
        pool = np.flatnonzero(labels == c)
        idx.extend(rng.choice(pool, size=n // 2, replace=False).tolist())
    return sorted(idx)


def quantize_int8(fp32_onnx, int8_onnx, n_calib=200, seed=SEED):
    """Static INT8 PTQ: QDQ format, per-channel int8 weights, int8 activations.

    The waveform branch (AveragePool -> Transpose -> LSTM) is left in float32:
    ONNX Runtime's static/QDQ quantizer has no LSTM support (only dynamic
    quantization does), and inserting an 8-bit Q/DQ on the raw waveform in front
    of a float LSTM would only add error. The CNN branch and both FC layers are
    quantized. Returns the list of node types left in float.
    """
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                          QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_onnx, int8_onnx = Path(fp32_onnx), Path(int8_onnx)
    wave, mel, _ = get_tensors("train")
    idx = calibration_indices(n_calib, seed)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(idx)

        def get_next(self):
            i = next(self.it, None)
            if i is None:
                return None
            return {k: v.numpy() for k, v in
                    zip(INPUT_NAMES, model_inputs(wave[i:i + 1], mel[i:i + 1]))}

    pre = int8_onnx.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32_onnx), str(pre), skip_symbolic_shape=True)

    # Everything upstream of (and including) the LSTM stays float.
    g = onnx.load(str(pre)).graph
    producer = {o: n for n in g.node for o in n.output}
    exclude, stack = set(), [n for n in g.node if n.op_type == "LSTM"]
    while stack:
        n = stack.pop()
        if n.name in exclude:
            continue
        exclude.add(n.name)
        stack.extend(producer[i] for i in n.input if i in producer)

    quantize_static(
        str(pre), str(int8_onnx), Reader(),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=sorted(exclude),
        extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
    )
    pre.unlink(missing_ok=True)
    return sorted({n.op_type for n in g.node if n.name in exclude})


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
