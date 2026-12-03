"""Shared scoring script for the lean_icbhi compression benchmark.

Every method is scored by this file only, always on results/lean_icbhi/test_split.csv.

    python src/compression/evaluate.py --name int8_ptq --onnx results/compression/int8_ptq/lean_int8.onnx
    python src/compression/evaluate.py --name fp32_torch --torch results/lean_icbhi/best_model.pt

Accepts an ONNX file or a PyTorch model (LEAN state_dict, or a whole pickled
module for pruned architectures) and writes <out>/metrics.json with:

  accuracy, macro-F1 (+ patient-clustered bootstrap 95% CI), AUROC,
  per-class sensitivity/specificity, confusion matrix,
  parameter counts (total and nonzero), model file size,
  FLOPs and BOPs (overall and per layer).

Conventions
-----------
FLOPs   multiply-accumulates for one 5 s clip over the weight-bearing layers
        (Conv, Linear/Gemm, LSTM), using thop's counting rules (Conv: out_elems
        * Cin/groups * kh*kw; Linear: in*out; LSTM: thop's count_lstm). Pooling
        is weightless and <0.2% of the total, so it is excluded. The PyTorch
        path calls thop directly; the ONNX path re-implements the same rules on
        the ONNX graph, and `python src/compression/evaluate.py --selftest`
        asserts the two agree.
BOPs    sum over layers of FLOPs_l * w_bits_l * a_bits_l / (32*32), i.e.
        "FP32-equivalent FLOPs". With uniform bit widths this is exactly
        FLOPs * w_bits * a_bits / 1024. Bit widths are read from the artifact
        (a layer is 8-bit only if it is really wrapped in Q/DQ nodes), so a
        layer the quantizer skipped (the LSTM) is charged at 32x32. `--bits-json`
        overrides per-layer bits for models whose bit widths cannot be stored in
        the artifact (GETA mixed precision).
*_sparse_theoretical
        the same quantity scaled per layer by the fraction of nonzero weights.
        This is the number sparsity papers report; a dense MCU kernel
        (CMSIS-NN / X-CUBE-AI) still executes the dense count.
size    file_size_bytes is the artifact on disk. weight_bytes_dense is
        sum(params_l * w_bits_l / 8); weight_bytes_sparse_theoretical counts
        nonzero weights only and ignores sparse-index overhead.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import common as C

QUANT_PARAM_TAGS = ("d_quant", "q_m_", "t_quant")
LABELS = [0, 1]  # 0 = normal, 1 = crackle and/or wheeze in the 5 s chunk


# ----------------------------------------------------------------------------
# Classification metrics
# ----------------------------------------------------------------------------
def _macro_f1(y, p):
    f = []
    for c in LABELS:
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def patient_bootstrap(y, p, groups, n_boot=2000, seed=0, p_ref=None):
    """Patient-clustered bootstrap of macro-F1 (or of the paired difference
    macro-F1(p) - macro-F1(p_ref) when p_ref is given). Chunks from one patient
    overlap by 50% and are strongly correlated, so patients are resampled."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        s = _macro_f1(y[idx], p[idx])
        if p_ref is not None:
            s -= _macro_f1(y[idx], p_ref[idx])
        stats.append(s)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [float(lo), float(hi)]


def classification_metrics(y, pred, prob1, groups):
    from sklearn.metrics import confusion_matrix, roc_auc_score
    y, pred = np.asarray(y), np.asarray(pred)
    cm = confusion_matrix(y, pred, labels=LABELS)
    per_class = {}
    for c in LABELS:
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        per_class[str(c)] = {
            "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
            "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        }
    return {
        "n": int(len(y)),
        "n_patients": int(len(np.unique(groups))),
        "accuracy": float((y == pred).mean()),
        "macro_f1": _macro_f1(y, pred),
        "macro_f1_ci95_patient_bootstrap": patient_bootstrap(y, pred, groups),
        "auroc": float(roc_auc_score(y, prob1)) if len(set(y.tolist())) == 2 else None,
        # headline pair: positive class = 1 (abnormal sound present)
        "sensitivity": per_class["1"]["sensitivity"],
        "specificity": per_class["1"]["specificity"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "predicted_positive_rate": float((pred == 1).mean()),
    }


# ----------------------------------------------------------------------------
# Complexity: shared FLOP rules (identical to thop's)
# ----------------------------------------------------------------------------
def lstm_cell_ops(input_size, hidden, bias=True):
    state = (input_size + hidden) * hidden + hidden
    if bias:
        state += hidden * 2
    return state * 4 + hidden * 3 + hidden


def _finish(layers, name_bits=None):
    """Adds bit widths, BOPs and totals to a per-layer list."""
    name_bits = name_bits or {}
    tot = dict(flops=0, flops_sp=0.0, bops=0.0, bops_sp=0.0, params=0, nonzero=0,
               wb_dense=0.0, wb_sparse=0.0)
    for L in layers:
        if L["name"] in name_bits:
            L["w_bits"], L["a_bits"] = name_bits[L["name"]]
        density = L["nonzero"] / L["params"] if L["params"] else 1.0
        L["density"] = density
        L["bops"] = L["flops"] * L["w_bits"] * L["a_bits"] / 1024.0
        tot["flops"] += L["flops"]
        tot["flops_sp"] += L["flops"] * density
        tot["bops"] += L["bops"]
        tot["bops_sp"] += L["bops"] * density
        tot["params"] += L["params"]
        tot["nonzero"] += L["nonzero"]
        tot["wb_dense"] += L["params"] * L["w_bits"] / 8.0
        tot["wb_sparse"] += L["nonzero"] * L["w_bits"] / 8.0
    return {
        "params_total": int(tot["params"]),
        "params_nonzero": int(tot["nonzero"]),
        "flops": int(tot["flops"]),
        "flops_sparse_theoretical": int(round(tot["flops_sp"])),
        "bops": float(tot["bops"]),
        "bops_sparse_theoretical": float(tot["bops_sp"]),
        "weight_bytes_dense": int(round(tot["wb_dense"])),
        "weight_bytes_sparse_theoretical": int(round(tot["wb_sparse"])),
        "layers": layers,
    }


# ---- PyTorch path (thop) ---------------------------------------------------
def torch_complexity(model, bits=None):
    import warnings
    import copy
    import thop
    import torch
    # BatchNorm is folded into the preceding conv first (as ONNX export does),
    # so both counters see biased convs and no BN; any BN that cannot be folded
    # (non-ResNet layout, quant-aware conv subclasses) is skipped below.
    m = C.fold_bn(model)
    # Quant-aware subclasses (e.g. GETA's QuantizeConv2d / QuantizeLinear) are
    # counted with the rule of the layer type they extend.
    from thop.profile import register_hooks
    custom = {}
    for mod in m.modules():
        t = type(mod)
        if t not in register_hooks:
            for base, fn in register_hooks.items():
                if isinstance(mod, base) and base is not torch.nn.Sequential:
                    custom[t] = fn
                    break
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, info = thop.profile(m, inputs=C.example_inputs(), verbose=False,
                                  ret_layer_info=True, custom_ops=custom)
    ops = {}

    def walk(d, prefix=""):
        for k, (o, _, sub) in d.items():
            ops[prefix + k] = float(o)
            walk(sub, prefix + k + ".")

    walk(info)
    layers = []
    for name, mod in m.named_modules():
        # learned quantizer scalars (step size, range, exponent) are not weights
        own = [p for n, p in mod.named_parameters(recurse=False)
               if not any(q in n for q in QUANT_PARAM_TAGS)]
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            continue
        if not own or len(list(mod.children())) > 0:
            continue  # weight-bearing leaf layers only
        layers.append({
            "name": name, "type": type(mod).__name__, "flops": int(ops.get(name, 0)),
            "params": int(sum(p.numel() for p in own)),
            "nonzero": int(sum(int(torch.count_nonzero(p)) for p in own)),
            # layers that simulate quantization report their own bit widths
            "w_bits": int(getattr(mod, "weight_bit", 32)),
            "a_bits": int(getattr(mod, "activation_bit", 32)),
        })
    return _finish(layers, bits)


# ---- ONNX path ---------------------------------------------------------------
def onnx_complexity(path, bits=None):
    import onnx
    from onnx import numpy_helper, shape_inference

    model = shape_inference.infer_shapes(onnx.load(str(path)))
    g = model.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:  # Constant nodes act as initializers too
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    init[n.output[0]] = numpy_helper.to_array(a.t)
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for k, v in init.items():
        shapes.setdefault(k, list(v.shape))
    producer = {o: n for n in g.node for o in n.output}

    def resolve(name):
        """(array, bits) for a weight input; follows DequantizeLinear."""
        if name in init:
            return init[name], 32
        n = producer.get(name)
        if n is not None and n.op_type == "DequantizeLinear" and n.input[0] in init:
            a = init[n.input[0]]
            return a, a.dtype.itemsize * 8
        return None, 32

    def act_bits(name):
        """Bit width of an activation: 8 if it arrives through a Q/DQ pair."""
        n = producer.get(name)
        while n is not None and n.op_type in ("Flatten", "Reshape", "Squeeze",
                                              "Unsqueeze", "Transpose", "Identity"):
            n = producer.get(n.input[0])
        if n is not None and n.op_type == "DequantizeLinear":
            zp = init.get(n.input[2]) if len(n.input) > 2 else None
            return (zp.dtype.itemsize * 8) if zp is not None else 8
        return 32

    def attr(n, key, default=None):
        for a in n.attribute:
            if a.name == key:
                return a.i if a.type == onnx.AttributeProto.INT else list(a.ints)
        return default

    layers, counts = [], {}

    def add(n, flops, weights, a_bits):
        k = counts.get(n.op_type, 0)
        counts[n.op_type] = k + 1
        arrs = [w for w, _ in weights if w is not None]
        w_bits = weights[0][1] if weights and weights[0][0] is not None else a_bits
        layers.append({
            "name": f"{n.op_type}_{k}", "onnx_node": n.name, "type": n.op_type,
            "flops": int(flops),
            "params": int(sum(a.size for a in arrs)),
            "nonzero": int(sum(np.count_nonzero(a) for a in arrs)),
            "w_bits": int(w_bits), "a_bits": int(a_bits),
        })

    for n in g.node:
        t = n.op_type
        if t == "Conv":
            w, wb = resolve(n.input[1])
            b = resolve(n.input[2]) if len(n.input) > 2 else (None, 32)
            out = shapes[n.output[0]]
            groups = attr(n, "group", 1) or 1
            flops = int(np.prod(out)) * (w.shape[1]) * int(np.prod(w.shape[2:]))
            del groups  # w.shape[1] is already Cin/groups
            add(n, flops, [(w, wb), b], act_bits(n.input[0]))
        elif t in ("Gemm", "MatMul"):
            w, wb = resolve(n.input[1])
            if w is None:
                continue
            b = resolve(n.input[2]) if len(n.input) > 2 else (None, 32)
            add(n, int(w.size), [(w, wb), b], act_bits(n.input[0]))
        elif t == "LSTM":
            w, wb = resolve(n.input[1])   # [dirs, 4H, In]
            r = resolve(n.input[2])       # [dirs, 4H, H]
            b = resolve(n.input[3]) if len(n.input) > 3 and n.input[3] else (None, 32)
            dirs, four_h, in_size = w.shape
            hidden = four_h // 4
            steps = shapes[n.input[0]][0]
            flops = lstm_cell_ops(in_size, hidden, b[0] is not None) * dirs * steps
            add(n, flops, [(w, wb), r, b], act_bits(n.input[0]))
    return _finish(layers, bits)


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
def predict_onnx(path, wave, mel):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    inputs = [t_.numpy() for t_ in C.model_inputs(wave, mel)]
    logits, t = [], []
    for i in range(len(wave)):
        feed = {k: v[i:i + 1] for k, v in zip(C.INPUT_NAMES, inputs)}
        t0 = time.perf_counter()
        logits.append(sess.run(None, feed)[0][0])
        t.append(time.perf_counter() - t0)
    return np.stack(logits), float(np.median(t) * 1e3)


def predict_torch(model, wave, mel, batch=64):
    import torch
    model = model.to(C.DEVICE).eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(wave), batch):
            x = C.model_inputs(wave[s:s + batch].to(C.DEVICE),
                               mel[s:s + batch].to(C.DEVICE))
            out.append(model(*x).float().cpu())
    return torch.cat(out).numpy(), None


def load_torch_model(path):
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        model = C.new_model()
        model.load_state_dict(obj)
        return model
    return obj


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def evaluate_artifact(name, onnx_path=None, torch_model=None, torch_path=None,
                      out_dir=None, bits=None, split="test", extra=None,
                      size_path=None, quiet=False):
    """Scores one artifact and writes <out_dir>/metrics.json (+ predictions.csv).

    bits: optional {layer_name: [w_bits, a_bits]} override (see module docstring).
    size_path: file whose size is reported (defaults to the evaluated artifact).
    extra: dict merged into the JSON (method notes, deployability, ...).
    """
    out_dir = Path(out_dir) if out_dir else C.OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    wave, mel, label = C.get_tensors(split)
    df = C.load_split(split)
    groups = (
        df["patient_group"] if "patient_group" in df.columns
        else df["chunk_name"].str.split("_").str[0]
    ).to_numpy()

    if onnx_path is not None:
        logits, host_ms = predict_onnx(onnx_path, wave, mel)
        comp = onnx_complexity(onnx_path, bits)
        artifact, fmt = Path(onnx_path), "onnx"
    else:
        if torch_model is None:
            torch_model = load_torch_model(torch_path)
        logits, host_ms = predict_torch(torch_model, wave, mel)
        comp = torch_complexity(torch_model, bits)
        artifact, fmt = (Path(torch_path) if torch_path else None), "pytorch"

    e = np.exp(logits - logits.max(1, keepdims=True))
    prob1 = e[:, 1] / e.sum(1)
    pred = logits.argmax(1)
    y = label.numpy()

    size_file = Path(size_path) if size_path else artifact
    res = {
        "name": name,
        "format": fmt,
        "artifact": str(artifact.relative_to(C.ROOT)).replace("\\", "/")
        if artifact and artifact.is_absolute() and C.ROOT in artifact.parents
        else (str(artifact).replace("\\", "/") if artifact else None),
        "split": split,
    }
    res.update(classification_metrics(y, pred, prob1, groups))
    res["file_size_bytes"] = int(os.path.getsize(size_file)) if size_file else None
    res["host_cpu_latency_ms_onnxruntime_1thread"] = host_ms  # desktop CPU, NOT the MCU
    res.update(comp)
    if extra:
        res.update(extra)
    C.write_json(res, out_dir / "metrics.json")

    import pandas as pd
    pd.DataFrame({"chunk_name": df["chunk_name"], "patient_id": groups, "label": y,
                  "pred": pred, "prob1": prob1}).to_csv(
        out_dir / f"predictions_{split}.csv", index=False)

    if not quiet:
        lo, hi = res["macro_f1_ci95_patient_bootstrap"]
        size = f"{res['file_size_bytes'] / 1024:.1f} KB" if res["file_size_bytes"] else "n/a"
        print(f"[{name}] macro-F1 {res['macro_f1']:.4f} (95% CI {lo:.3f}-{hi:.3f}) "
              f"acc {res['accuracy']:.4f} sens {res['sensitivity']:.3f} "
              f"spec {res['specificity']:.3f} | params {res['params_nonzero']:,}/"
              f"{res['params_total']:,} | size {size} | "
              f"FLOPs {res['flops'] / 1e6:.2f}M BOPs {res['bops'] / 1e6:.2f}M")
    return res


def selftest():
    """thop (PyTorch) and the ONNX counter must agree on the FP32 baseline, and
    the re-scored baseline must reproduce results/lean_icbhi/test_metrics.json."""
    model = C.load_baseline()
    C.check_split_matches_cache()
    onnx_path = C.export_onnx(model, C.OUT_ROOT / "_selftest" / f"{C.TAG}_fp32.onnx")
    a, b = torch_complexity(model), onnx_complexity(onnx_path)
    print("thop  :", a["flops"], a["params_total"], [(L["name"], L["flops"]) for L in a["layers"]])
    print("onnx  :", b["flops"], b["params_total"], [(L["name"], L["flops"]) for L in b["layers"]])
    assert a["flops"] == b["flops"], "FLOP counters disagree"
    assert a["params_total"] == b["params_total"], "param counts disagree"
    r_t = evaluate_artifact("_selftest_torch", torch_model=model,
                            out_dir=C.OUT_ROOT / "_selftest")
    r_o = evaluate_artifact("_selftest_onnx", onnx_path=onnx_path,
                            out_dir=C.OUT_ROOT / "_selftest")
    with open(C.BASE_DIR / "test_metrics.json") as f:
        ref = json.load(f)
    for r in (r_t, r_o):
        # ResNet: the baseline was scored on the GPU, where cuDNN convolutions
        # run in TF32. On the CPU (PyTorch or ONNX Runtime) logits move by up to
        # 0.02 and test chunk 628, whose logit margin is 0.003, flips. The GPU
        # PyTorch path must match exactly; the ONNX path may differ by one chunk.
        flips = sum(abs(a - b) for ra, rb in zip(r["confusion_matrix"],
                                                 ref["confusion_matrix"])
                    for a, b in zip(ra, rb)) // 2
        allowed = 1 if (C.IS_RESNET and r is r_o) else 0
        assert flips <= allowed, (
            r["name"], r["confusion_matrix"], ref["confusion_matrix"])
        if flips:
            print(f"note: {r['name']} differs from test_metrics.json by {flips} chunk")
    print("selftest OK: counters agree and baseline test metrics are reproduced")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name")
    ap.add_argument("--onnx")
    ap.add_argument("--torch", help="LEAN state_dict or whole pickled module")
    ap.add_argument("--out", help="output dir (default results/compression/<name>)")
    ap.add_argument("--bits-json", help='{"layer": [w_bits, a_bits], ...} override')
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.name or not (a.onnx or a.torch):
        ap.error("--name and one of --onnx/--torch are required")
    bits = json.load(open(a.bits_json)) if a.bits_json else None
    evaluate_artifact(a.name, onnx_path=a.onnx, torch_path=a.torch, out_dir=a.out,
                      bits=bits, split=a.split)


if __name__ == "__main__":
    main()
