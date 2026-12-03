"""Step 4: deployment artifacts + flash / RAM estimates for the STM32N6.

    python src/compression/deploy_prep.py

For every deployable model this writes to results/compression/deploy/stm32n6/
    <name>.onnx          the scored model with the unused LSTM outputs removed
    <name>_unidir.onnx   same network with the BiLSTM split into two forward
                         LSTMs (fallback if the converter rejects
                         direction=bidirectional); numerically identical
and results/compression/deploy/
    val_io.npz           20 test clips + reference logits for validate-on-target
    deploy_report.csv    per-model flash / RAM ESTIMATES and deployability notes

The ST toolchain (ST Edge AI Core / X-CUBE-AI) is not installed on the machine
that produced these files, so flash and RAM here are estimates computed from
the ONNX graph, not `stedgeai analyze` output:
    flash_weights_kb_est   bytes of all weight/bias tensors as stored
    ram_peak_kb_est        peak sum of live activation tensors under an ideal
                           planner, executing the graph in file order with
                           Q/DQ pairs fused into int8 kernels and ReLU/Clip/
                           reshape ops done in place (no runtime overhead, no
                           kernel scratch buffers)
Replace them with the analyze numbers (see DEPLOY.md).
"""
import copy
import shutil

import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn as nn
from onnx import numpy_helper, shape_inference

import common as C

DEPLOY = C.OUT_ROOT / "deploy"
STM = DEPLOY / "stm32n6"

# name -> (scored onnx, pytorch source for the unidir rebuild, is_int8)
MODELS = {
    "fp32_baseline": ("fp32_baseline/lean_fp32.onnx", "baseline", False),
    "int8_ptq": ("int8_ptq/lean_int8.onnx", "baseline", True),
    "prune30_int8": ("prune30_int8/lean_pruned_int8.onnx", "prune30_int8/pruned_model.pt", True),
    "prune50_int8": ("prune50_int8/lean_pruned_int8.onnx", "prune50_int8/pruned_model.pt", True),
    "prune70_int8": ("prune70_int8/lean_pruned_int8.onnx", "prune70_int8/pruned_model.pt", True),
    "geta_int8": ("geta_int8/lean_geta_int8.onnx", "geta", True),
    "hybrid_prune_qat": ("hybrid_prune_qat/lean_hybrid_int8.onnx",
                         "hybrid_prune_qat/sparse_model.pt", True),
}


INPLACE_OPS = ("Relu", "Clip", "Unsqueeze", "Squeeze", "Flatten", "Reshape", "Identity")


# ----------------------------------------------------------------------------
# Graph helpers
# ----------------------------------------------------------------------------
def strip_unused_lstm_outputs(path_in, path_out):
    """LEAN only uses the final hidden state (Y_h). Dropping the unused sequence
    output Y (5000 x 2 x H floats = 1.25 MB at H=32) and Y_c keeps a naive
    converter from allocating them."""
    m = onnx.load(str(path_in))
    used = {i for n in m.graph.node for i in n.input} | {o.name for o in m.graph.output}
    for n in m.graph.node:
        if n.op_type == "LSTM":
            outs = [o if o in used else "" for o in n.output]
            while outs and outs[-1] == "":
                outs.pop()
            del n.output[:]
            n.output.extend(outs)
    onnx.checker.check_model(m)
    onnx.save(m, str(path_out))


class LEANUnidir(nn.Module):
    """LEAN with the BiLSTM written as two forward LSTMs (the backward one runs
    on the time-reversed sequence). Same weights, same output."""

    def __init__(self, lean):
        super().__init__()
        self.wave_pool, self.cnn, self.fc1, self.fc2 = lean.wave_pool, lean.cnn, lean.fc1, lean.fc2
        H = lean.lstm.hidden_size
        self.lstm_f = nn.LSTM(1, H, batch_first=True)
        self.lstm_b = nn.LSTM(1, H, batch_first=True)
        sd = lean.lstm.state_dict()
        self.lstm_f.load_state_dict({k: v for k, v in sd.items() if "reverse" not in k})
        self.lstm_b.load_state_dict({k.replace("_reverse", ""): v
                                     for k, v in sd.items() if "reverse" in k})

    def forward(self, wave_1d, spec_2d):
        w = self.wave_pool(wave_1d.unsqueeze(1)).transpose(1, 2)
        _, (hf, _) = self.lstm_f(w)
        _, (hb, _) = self.lstm_b(torch.flip(w, dims=[1]))
        combined = torch.cat((hf[-1], hb[-1], self.cnn(spec_2d.unsqueeze(1))), dim=1)
        return self.fc2(torch.relu(self.fc1(combined)))


def load_source(src):
    if src == "baseline":
        return C.load_baseline()
    if src == "geta":
        from geta_finalize import load_baked, with_input_clips
        model, blob = load_baked("geta_int8")
        return with_input_clips(model, blob["bits"])
    obj = torch.load(C.OUT_ROOT / src, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        m = C.LEAN()
        m.load_state_dict(obj)
        return m.eval()
    return obj.eval()


def run_onnx(path, wave, mel):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"wave": wave[i:i + 1], "mel": mel[i:i + 1]})[0]
                           for i in range(len(wave))])


# ----------------------------------------------------------------------------
# Memory estimates
# ----------------------------------------------------------------------------
def estimate_memory(path):
    m = shape_inference.infer_shapes(onnx.load(str(path)))
    g = m.graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    flash = sum(a.nbytes for a in init.values())
    numel = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        numel[vi.name] = int(np.prod([d.dim_value for d in vi.type.tensor_type.shape.dim] or [1]))
    nodes = [n for n in g.node if n.op_type != "Constant"]
    const = set(init) | {o for n in g.node if n.op_type == "Constant" for o in n.output}
    consumers = {}
    for n in nodes:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    graph_out = {o.name for o in g.output}

    # Fuse QDQ: an op whose outputs all feed QuantizeLinear runs as an int8 kernel.
    alias, q_out, skip = {}, set(), set()
    for n in nodes:
        if n.op_type == "QuantizeLinear":
            q_out.add(n.output[0])
    for n in nodes:
        if n.op_type == "DequantizeLinear" and n.input[0] not in const:
            cons = consumers.get(n.output[0], [])
            if cons and n.output[0] not in graph_out:
                alias[n.output[0]] = n.input[0]      # int8 tensor read directly
                skip.add(id(n))
        elif n.op_type == "DequantizeLinear":
            skip.add(id(n))                           # weight dequant: lives in flash
    for n in nodes:
        if n.op_type in ("QuantizeLinear", "DequantizeLinear"):
            continue
        for o in n.output:
            cons = consumers.get(o, [])
            if o and cons and all(c.op_type == "QuantizeLinear" for c in cons):
                alias[o] = cons[0].output[0]
                for c in cons:
                    alias[c.output[0]] = cons[0].output[0]
                    skip.add(id(c))

    # Shape-only ops are views and ReLU/Clip run in place in MCU runtimes.
    for n in nodes:
        if n.op_type in INPLACE_OPS and id(n) not in skip and n.output[0] not in alias:
            alias[n.output[0]] = n.input[0]
            skip.add(id(n))

    def res(t):
        seen = set()
        while t in alias and t not in seen and alias[t] != t:
            seen.add(t)
            t = alias[t]
        return t

    def nbytes(t):
        return numel.get(t, 0) * (1 if t in q_out else 4)

    steps = []
    for n in nodes:
        if id(n) in skip:
            continue
        ins = [res(i) for i in n.input if i and i not in const]
        outs = [res(o) for o in n.output if o and (consumers.get(o) or o in graph_out)]
        steps.append((n, ins, outs))
    last_use, born = {}, {i.name: -1 for i in g.input if i.name not in const}
    for k, (_, ins, outs) in enumerate(steps):
        for t in ins:
            last_use[t] = k
        for t in outs:
            born.setdefault(t, k)
    for o in graph_out:
        last_use[res(o)] = len(steps)
    peak, where = 0, None
    for k, (n, _, _) in enumerate(steps):
        live = sum(nbytes(t) for t, b in born.items() if b <= k <= last_use.get(t, b))
        if live > peak:
            peak, where = live, n.op_type
    lstm_seq = 0
    for n in g.node:
        if n.op_type == "LSTM":
            w = init.get(n.input[1])
            if w is None:  # QDQ weights
                continue
            steps_t = [d.dim_value for vi in list(g.value_info) + list(g.input)
                       if vi.name == n.input[0] for d in vi.type.tensor_type.shape.dim][0]
            lstm_seq += steps_t * w.shape[0] * (w.shape[1] // 4) * 4
    return {"flash_weights_kb_est": flash / 1024, "ram_peak_kb_est": peak / 1024,
            "ram_peak_at": where,
            "ram_extra_kb_if_lstm_sequence_output_allocated": lstm_seq / 1024}


def main():
    STM.mkdir(parents=True, exist_ok=True)
    wave, mel, label = C.get_tensors("test")
    rng = np.random.default_rng(C.SEED)
    idx = np.sort(rng.choice(len(label), 20, replace=False))
    vw, vm = wave[idx].numpy(), mel[idx].numpy()

    rows = []
    for name, (rel, src, is_int8) in MODELS.items():
        scored = C.OUT_ROOT / rel
        if not scored.exists():
            print("skip (missing):", name)
            continue
        primary = STM / f"{name}.onnx"
        strip_unused_lstm_outputs(scored, primary)
        ref = run_onnx(scored, vw, vm)
        err_primary = float(np.abs(run_onnx(primary, vw, vm) - ref).max())

        # unidirectional fallback, rebuilt from the PyTorch weights
        uni = STM / f"{name}_unidir.onnx"
        uni_fp32 = STM / f"_{name}_unidir_fp32.onnx"
        C.export_onnx(LEANUnidir(copy.deepcopy(load_source(src))), uni_fp32)
        if is_int8:
            C.quantize_int8(uni_fp32, uni)
            uni_fp32.unlink()
        else:
            shutil.move(str(uni_fp32), str(uni))
        strip_unused_lstm_outputs(uni, uni)
        out_uni = run_onnx(uni, vw, vm)
        err_uni = float(np.abs(out_uni - ref).max())
        agree = float((out_uni.argmax(1) == ref.argmax(1)).mean())

        mem = estimate_memory(primary)
        ops = sorted({n.op_type for n in onnx.load(str(primary)).graph.node})
        rows.append({
            "model": name, "artifact": f"deploy/stm32n6/{name}.onnx",
            "fallback_artifact": f"deploy/stm32n6/{name}_unidir.onnx",
            "file_kb": primary.stat().st_size / 1024,
            **mem,
            "fits_stm32n6_flash_64mb": mem["flash_weights_kb_est"] < 64 * 1024,
            "fits_stm32n6_sram_4200kb": mem["ram_peak_kb_est"] < 4.2 * 1024,
            "fits_pico2_flash_4mb": mem["flash_weights_kb_est"] < 4 * 1024,
            "fits_pico2_sram_520kb": mem["ram_peak_kb_est"] < 520,
            "flash_kb_stedgeai_analyze": "", "ram_kb_stedgeai_analyze": "",
            "strip_max_abs_err": err_primary, "unidir_max_abs_err": err_uni,
            "unidir_argmax_agreement": agree, "onnx_ops": " ".join(ops),
        })
        print(f"{name:18s} flash~{mem['flash_weights_kb_est']:7.1f} KB  "
              f"RAM~{mem['ram_peak_kb_est']:7.1f} KB (peak at {mem['ram_peak_at']})  "
              f"unidir err {err_uni:.2e} agree {agree:.2f}")

    ref_model = C.OUT_ROOT / MODELS["fp32_baseline"][0]
    np.savez(DEPLOY / "val_io.npz", m_inputs_1=vw, m_inputs_2=vm,
             m_outputs_1=run_onnx(ref_model, vw, vm), labels=label[idx].numpy(),
             test_indices=idx)
    pd.DataFrame(rows).round(4).to_csv(DEPLOY / "deploy_report.csv", index=False)
    print("wrote", DEPLOY / "deploy_report.csv")


if __name__ == "__main__":
    main()
