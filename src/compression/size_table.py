"""Step 0.3: size table for the four ICBHI baselines.

    python src/compression/size_table.py

Writes results/compression/size_table.csv with parameter counts, FP32 size,
estimated INT8 size, an estimated peak activation footprint, and whether each
model fits the two target boards. RAM numbers are ESTIMATES (see `ram_note`);
the real figures come from `stedgeai analyze` / the TFLite Micro arena.
"""
import json

import pandas as pd
import torch

import common as C
from models.ast import get_ast
from models.efficientat import get_efficientat
from models.resnet import get_resnet18_pretrained

BOARDS = {
    # name: (flash bytes, SRAM bytes)
    "stm32n6": (64 * 1024 ** 2, int(4.2 * 1024 ** 2)),   # NUCLEO-N657X0-Q
    "pico2": (4 * 1024 ** 2, 520 * 1024),                 # RP2350
}


def build(name):
    if name == "lean":
        return C.LEAN(), (torch.zeros(1, C.WAVE_LEN), torch.zeros(1, *C.MEL_SHAPE))
    if name == "resnet":
        return get_resnet18_pretrained(), (torch.zeros(1, 1, *C.MEL_SHAPE),)
    if name == "efficientat":
        return get_efficientat(), (torch.zeros(1, 1, *C.MEL_SHAPE),)
    if name == "ast":
        return get_ast(), (torch.zeros(1, C.MEL_SHAPE[1], C.MEL_SHAPE[0]),)
    raise ValueError(name)


def peak_activation_elems(model, inputs):
    """Largest (inputs + output) element count over conv / linear / pooling /
    LSTM layers. Activations and batch-norm are skipped because MCU runtimes
    fuse them into the preceding layer.

    A lower bound on peak RAM: it ignores tensors kept alive across layers
    (residual skips, a second model input) and runtime overhead.
    """
    counted = (torch.nn.modules.conv._ConvNd, torch.nn.Linear, torch.nn.LSTM,
               torch.nn.modules.pooling._MaxPoolNd, torch.nn.modules.pooling._AvgPoolNd,
               torch.nn.modules.pooling._AdaptiveAvgPoolNd)
    peak = {"n": 0, "layer": None}

    def numel(x):
        if torch.is_tensor(x):
            return x.numel()
        if isinstance(x, (tuple, list)):
            return sum(numel(i) for i in x)
        return 0

    def hook(mod, inp, out):
        n = numel(inp) + numel(out)
        if n > peak["n"]:
            peak["n"], peak["layer"] = n, type(mod).__name__

    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, counted)]
    with torch.no_grad():
        model.eval()(*inputs)
    for h in hs:
        h.remove()
    return peak["n"], peak["layer"]


def fits(nbytes, limit):
    return "yes" if nbytes <= limit else "no"


def main():
    rows = []
    for name in ["lean", "efficientat", "resnet", "ast"]:
        run = C.ROOT / "results" / f"{name}_icbhi"
        model, inputs = build(name)
        model.load_state_dict(torch.load(run / "best_model.pt", map_location="cpu",
                                         weights_only=True))
        params = sum(p.numel() for p in model.parameters())
        peak, layer = peak_activation_elems(model, inputs)
        with open(run / "test_metrics.json") as f:
            tm = json.load(f)
        fp32, int8 = params * 4, params * 1
        row = {
            "model": name,
            "run": f"{name}_icbhi",
            "test_macro_f1": round(tm["macro_f1"], 4),
            "test_accuracy": round(tm["accuracy"], 4),
            "params": params,
            "fp32_size_mb": round(fp32 / 1024 ** 2, 3),
            "int8_size_mb_est": round(int8 / 1024 ** 2, 3),
            "checkpoint_file_mb": round((run / "best_model.pt").stat().st_size / 1024 ** 2, 3),
            "peak_act_fp32_kb_est": round(peak * 4 / 1024, 1),
            "peak_act_int8_kb_est": round(peak / 1024, 1),
            "peak_act_layer": layer,
        }
        for board, (flash, ram) in BOARDS.items():
            row[f"{board}_flash_fp32"] = fits(fp32, flash)
            row[f"{board}_flash_int8"] = fits(int8, flash)
            row[f"{board}_ram_fp32_est"] = fits(peak * 4, ram)
            row[f"{board}_ram_int8_est"] = fits(peak, ram)
        note = ("lower bound: largest single conv/linear/pool/LSTM layer (inputs+output), weights assumed "
                "executed in place from flash")
        if name == "lean":
            # LEAN also takes the raw 5 s waveform: 80,000 float32 = 312.5 KB.
            wave_kb = C.WAVE_LEN * 4 / 1024
            total = peak / 1024 + wave_kb
            note += (f"; LEAN additionally needs the {wave_kb:.0f} KB float32 waveform "
                     f"input buffer. If it is still allocated while the CNN runs the "
                     f"INT8 peak is ~{total:.0f} KB, over the Pico 2's 520 KB, so "
                     f"pico2_ram_int8_est is MARGINAL (fits only if the runtime frees "
                     f"or reuses the waveform buffer before the conv layer)")
            row["pico2_ram_int8_est"] = "marginal"
        row["ram_note"] = note
        rows.append(row)

    df = pd.DataFrame(rows)
    C.OUT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.OUT_ROOT / "size_table.csv", index=False)
    print(df.drop(columns=["ram_note", "run"]).T.to_string())


if __name__ == "__main__":
    main()
