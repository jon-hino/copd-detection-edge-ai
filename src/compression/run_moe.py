"""Step 3 (stretch): Hybrid Compression "full MoE".

    python src/compression/run_moe.py

Three Hybrid-compressed experts (run_hybrid.train_hybrid: gradual global
unstructured pruning + QAT, then INT8) plus a small gating network, combined as
in the paper with top-k gating (k = 2, noisy during training, Shazeer et al.):

    p(y | x) = sum_k G_k(x) * softmax(expert_k(x)),   G = softmax(top2(H(x)))

Experts all start from the same lean_icbhi checkpoint, so to give them some
diversity each one is trained on a different two-thirds of the training
PATIENTS (3 patient folds, expert k leaves fold k out) with its own seed.
The gate sees per-band mean and std of the mel spectrogram (256 features) and is
trained on the train split with the INT8 experts frozen; the gate epoch is
chosen on validation macro-F1.

The experts and the gate are merged into ONE ONNX graph so that evaluate.py
scores the ensemble like any other artifact. Its file size is the total flash
cost of storing all experts plus the gate, and its FLOPs are the sum of three
full inferences.

Outputs: results/compression/hybrid_moe/
    expert{0,1,2}/lean_expert_int8.onnx (+ metrics.json)   individual experts
    lean_hybrid_moe.onnx, metrics.json, moe_log.json       the ensemble
"""
import argparse

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import compose, helper

import common as C
from evaluate import _macro_f1, evaluate_artifact, predict_onnx
from run_hybrid import train_hybrid

N_EXPERTS, TOP_K = 3, 2


def patient_folds(n_folds=N_EXPERTS, seed=C.SEED):
    df = C.load_split("train")
    pids = np.array(sorted(df["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    fold_of = {p: i % n_folds for i, p in enumerate(pids)}
    return df["patient_id"].map(fold_of).to_numpy()


class MoEHead(nn.Module):
    """Gate + mixture. Inputs: mel and the experts' logits."""

    def __init__(self, n_experts=N_EXPERTS, hidden=16):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(256, hidden), nn.ReLU())
        self.h = nn.Linear(hidden, n_experts)
        self.noise = nn.Linear(hidden, n_experts)   # training-time noise scale only

    def gate(self, mel):
        feat = torch.cat((mel.mean(dim=2), mel.std(dim=2)), dim=1)
        z = self.body(feat)
        h = self.h(z)
        if self.training:
            h = h + torch.randn_like(h) * nn.functional.softplus(self.noise(z))
        # keep the top-2 of 3 scores: drop the smallest
        keep = h > h.min(dim=1, keepdim=True).values
        return torch.softmax(torch.where(keep, h, torch.full_like(h, -1e9)), dim=1)

    def forward(self, mel, l0, l1, l2):
        g = self.gate(mel)
        probs = torch.stack([torch.softmax(l, dim=1) for l in (l0, l1, l2)], dim=1)
        mix = (g.unsqueeze(2) * probs).sum(dim=1)
        return torch.log(mix + 1e-9)   # softmax(log p) = p, so argmax/AUROC work


def expert_logits(paths, split):
    wave, mel, _ = C.get_tensors(split)
    return [torch.from_numpy(predict_onnx(p, wave, mel)[0]) for p in paths]


def train_gate(paths, seed=C.SEED, epochs=300, lr=5e-3, log=print):
    torch.manual_seed(seed)
    _, mel_tr, y_tr = C.get_tensors("train")
    _, mel_va, y_va = C.get_tensors("val")
    log("  computing INT8 expert logits on train/val ...")
    l_tr, l_va = expert_logits(paths, "train"), expert_logits(paths, "val")
    head = MoEHead()
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.NLLLoss(weight=C.class_weights("cpu"))
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        head.train()
        opt.zero_grad()
        loss = crit(head(mel_tr, *l_tr), y_tr)
        loss.backward()
        opt.step()
        if (ep + 1) % 10 == 0:
            head.eval()
            with torch.no_grad():
                f1 = _macro_f1(y_va.numpy(), head(mel_va, *l_va).argmax(1).numpy())
                usage = head.gate(mel_va).mean(0).tolist()
            hist.append({"epoch": ep + 1, "train_loss": float(loss), "val_macro_f1": f1,
                         "mean_gate_weights_val": usage})
            if f1 > best:
                best, best_state = f1, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    expert_val = [_macro_f1(y_va.numpy(), l.argmax(1).numpy()) for l in l_va]
    log(f"  gate best val macro-F1 {best:.4f} | experts alone on val "
        f"{[round(v, 4) for v in expert_val]}")
    return head, hist, expert_val


def merge(paths, head, out_path):
    """One ONNX graph: wave, mel -> 3 experts -> gate/mixture -> log-probs."""
    import warnings
    head_path = out_path.with_name("_head.onnx")
    dummy = (torch.rand(1, *C.MEL_SHAPE), torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(head, dummy, str(head_path), input_names=["mel", "l0", "l1", "l2"],
                          output_names=["logits"], opset_version=17, dynamo=False)
    parts = [compose.add_prefix(onnx.load(str(p)), f"e{k}_") for k, p in enumerate(paths)]
    hd = compose.add_prefix(onnx.load(str(head_path)), "g_")
    head_path.unlink()

    nodes, inits = [], []
    for k, part in enumerate(parts):
        nodes.append(helper.make_node("Identity", ["wave"], [f"e{k}_wave"], name=f"fan_wave_{k}"))
        nodes.append(helper.make_node("Identity", ["mel"], [f"e{k}_mel"], name=f"fan_mel_{k}"))
        nodes.extend(part.graph.node)
        inits.extend(part.graph.initializer)
        nodes.append(helper.make_node("Identity", [f"e{k}_logits"], [f"g_l{k}"], name=f"to_gate_{k}"))
    nodes.append(helper.make_node("Identity", ["mel"], ["g_mel"], name="fan_mel_gate"))
    nodes.extend(hd.graph.node)
    inits.extend(hd.graph.initializer)
    nodes.append(helper.make_node("Identity", ["g_logits"], ["logits"], name="out"))

    f32 = onnx.TensorProto.FLOAT
    graph = helper.make_graph(
        nodes, "lean_hybrid_moe",
        [helper.make_tensor_value_info("wave", f32, [1, C.WAVE_LEN]),
         helper.make_tensor_value_info("mel", f32, [1, *C.MEL_SHAPE])],
        [helper.make_tensor_value_info("logits", f32, [1, 2])], initializer=inits)
    opsets = {}
    for m in parts + [hd]:
        for o in m.opset_import:
            opsets[o.domain] = max(opsets.get(o.domain, 0), o.version)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid(d, v)
                                                    for d, v in opsets.items()])
    model.ir_version = parts[0].ir_version
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsity", type=float, default=0.6)
    a = ap.parse_args()
    out = C.OUT_ROOT / "hybrid_moe"
    out.mkdir(parents=True, exist_ok=True)

    folds = patient_folds()
    paths, expert_rows = [], []
    for k in range(N_EXPERTS):
        print(f"== expert {k}: train patients outside fold {k}, seed {k} ==")
        idx = np.flatnonzero(folds != k)
        qat, history, _ = train_hybrid(a.sparsity, seed=k, train_idx=idx)
        sparsity = qat.sparsity()
        lean = qat.to_lean()
        edir = out / f"expert{k}"
        fp32 = C.export_onnx(lean, edir / "lean_expert_fp32.onnx")
        int8 = edir / "lean_expert_int8.onnx"
        C.quantize_int8(fp32, int8)
        r = evaluate_artifact(f"hybrid_moe_expert{k}", onnx_path=int8, out_dir=edir, extra={
            "method": f"MoE expert {k}: Hybrid prune+QAT trained without patient fold {k}",
            "layer_sparsity": sparsity, "train_chunks": int(len(idx))})
        paths.append(int8)
        expert_rows.append({"expert": k, "train_chunks": int(len(idx)),
                            "test_macro_f1": r["macro_f1"],
                            "file_kb": r["file_size_bytes"] / 1024, "history": history})

    head, gate_hist, expert_val = train_gate(paths)
    moe_path = out / "lean_hybrid_moe.onnx"
    merge(paths, head, moe_path)

    gate_params = sum(p.numel() for n, p in head.named_parameters() if not n.startswith("noise"))
    total_kb = moe_path.stat().st_size / 1024
    C.write_json({"experts": expert_rows, "expert_val_macro_f1": expert_val,
                  "gate_history": gate_hist, "gate_params_inference": gate_params,
                  "top_k": TOP_K, "flash_kb_total": total_kb}, out / "moe_log.json")
    evaluate_artifact("hybrid_moe", onnx_path=moe_path, extra={
        "method": f"Hybrid Compression full MoE: {N_EXPERTS} prune+QAT INT8 experts "
                  f"(different patient subsets and seeds) + top-{TOP_K} gate",
        "flash_kb_total": total_kb,
        "expert_file_kb": [r["file_kb"] for r in expert_rows],
        "expert_test_macro_f1": [r["test_macro_f1"] for r in expert_rows],
        "gate_params_inference": gate_params,
        "deployable": "no",
        "not_deployable_reason":
            "needs all experts plus the gate in flash and runs one full inference "
            "(including the 5000-step LSTM) per expert: 3x flash and 3x compute for "
            "one prediction",
    })


if __name__ == "__main__":
    main()
