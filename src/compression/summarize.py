"""Step 5: summary table + plots. Re-run any time; it only reads results.

    python src/compression/summarize.py

Reads   results/compression/<method>/metrics.json (written by evaluate.py)
        results/compression/deploy/deploy_report.csv (deploy_prep.py)
        results/compression/measured_latency.csv  <- YOU fill this in (see DEPLOY.md)
Writes  results/compression/summary.csv
        results/compression/pareto.png            macro-F1 vs model size
        results/compression/theory_vs_latency.png FLOPs / BOPs vs latency

measured_latency.csv is created once as an empty template and never overwritten.
Until it has numbers, theory_vs_latency.png falls back to desktop ONNX Runtime
latency, labelled as a host proxy.

Energy estimate = board active power x measured latency (an ESTIMATE):
  STM32N6  172 mA x 0.89 V = 153 mW   IDDCORE typ, Run mode, 800 MHz, all
           peripherals enabled, 25 C (DS14791 Rev 11, Table 34). Core rail only:
           excludes I/O rails, external flash, SMPS loss and NPU activity.
  Pico 2   9.38 mA x 5 V = 46.9 mW    VBUS, CoreMark single core
           (Raspberry Pi Pico 2 datasheet, Table 2). Whole board.
"""
import json
import warnings

import numpy as np
import pandas as pd

import common as C
from evaluate import patient_bootstrap

OUT = C.OUT_ROOT
POWER_MW = {"stm32n6_npu": 172 * 0.89, "stm32n6_cpu": 172 * 0.89, "pico2": 9.38 * 5.0}
TARGETS = list(POWER_MW)
FLASH_LIMIT_KB = {"STM32N6 flash (64 MB)": 64 * 1024, "Pico 2 flash (4 MB)": 4 * 1024}

# key, label, metrics path, family, deployable
ROWS = [
    ("fp32_baseline", "FP32 lean baseline", "fp32_baseline", "baseline", "y"),
    ("int8_ptq", "INT8 PTQ", "int8_ptq", "baseline", "y"),
    ("prune0_int8", "Fine-tune only -> INT8 (control, no pruning)", "prune0_int8",
     "sequential", "y"),
    ("prune30_int8", "Prune 30% -> INT8", "prune30_int8", "sequential", "y"),
    ("prune50_int8", "Prune 50% -> INT8", "prune50_int8", "sequential", "y"),
    ("prune70_int8", "Prune 70% -> INT8", "prune70_int8", "sequential", "y"),
    ("prune50_nolstm_int8", "Prune 50% -> INT8 (conv+fc1 only, GETA-matched control)",
     "prune50_nolstm_int8", "sequential", "y"),
    ("geta_mixed", "GETA-mixed (4-8 bit)", "geta_mixed", "joint-geta", "n"),
    ("geta_mixed_as_int8", "GETA-mixed forced into INT8", "geta_mixed/as_int8", "joint-geta", "y"),
    ("geta_int8", "GETA-INT8", "geta_int8", "joint-geta", "y"),
    ("hybrid_prune_qat", "Hybrid (prune+QAT)", "hybrid_prune_qat", "joint-hybrid", "y"),
    ("hybrid_moe", "Hybrid (full MoE)", "hybrid_moe", "joint-hybrid", "n"),
]
NOTES = {
    "fp32_baseline": "FP32 ONNX; LSTM is 94% of FLOPs",
    "int8_ptq": "LSTM stays float32 (no static-quant support): file 3x smaller, BOPs -6%",
    "prune0_int8": "control: same fine-tuning recipe as the pruned models, nothing "
                   "removed; isolates the effect of the extra fine-tuning",
    "prune50_nolstm_int8": "control: same prunable layers as GETA",
    "geta_mixed": "NOT deployable as-is: per-layer 4-6 bit weights from a learned "
                  "non-linear quantizer; accuracy from GETA fake-quant simulation; size "
                  "theoretical (params x bits / 8)",
    "geta_mixed_as_int8": "what you would flash: sub-8-bit size advantage is lost",
    "geta_int8": "GETA pruned fc1 units only (cannot prune/quantize LSTM); its "
                 "construct_subnet() failed, groups sliced with prune.py",
    "hybrid_prune_qat": "unstructured sparsity: dense kernels still execute/store every "
                        "zero; only *_sparse_theoretical shrinks",
    "hybrid_moe": "NOT deployable as-is: needs all experts + gate in flash and one "
                  "full inference per expert",
}


def load_metrics(rel):
    p = OUT / rel / "metrics.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def predictions(rel):
    for cand in (OUT / rel / "predictions_test.csv", OUT / rel / "sim" / "predictions_test.csv"):
        if cand.exists():
            return pd.read_csv(cand, dtype={"patient_id": str})
    return None


def reference_rows():
    """AST / ResNet / EfficientAT ICBHI baselines (reference only, not compressed)."""
    size = pd.read_csv(OUT / "size_table.csv").set_index("model")
    rows = []
    for name, label in (("efficientat", "EfficientAT (MobileNetV3-S) FP32 [ref]"),
                        ("resnet", "ResNet18 FP32 [ref]"), ("ast", "AST FP32 [ref]")):
        with open(C.ROOT / "results" / f"{name}_icbhi" / "test_metrics.json") as f:
            m = json.load(f)
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        flops, note = np.nan, "reference only (not compressed); metrics from results/%s_icbhi" % name
        try:
            import thop
            from size_table import build
            model, inputs = build(name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                flops, _ = thop.profile(model.eval(), inputs=inputs, verbose=False)
            if name == "ast":
                note += "; FLOPs are a thop lower bound (attention matmuls not counted)"
        except Exception as e:  # noqa: BLE001
            note += f"; FLOPs unavailable ({type(e).__name__})"
        s = size.loc[name]
        rows.append({
            "key": f"{name}_icbhi", "method": label, "family": "reference",
            "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "params_nonzero": int(s["params"]), "params_total": int(s["params"]),
            "size_kb": s["fp32_size_mb"] * 1024, "size_basis": "params x 4 bytes",
            "flops": flops, "bops": flops,
            "flash_kb_est": s["fp32_size_mb"] * 1024,
            "ram_kb_est": s["peak_act_fp32_kb_est"],
            "fits_stm32n6": "yes" if s["stm32n6_flash_fp32"] == "yes" and s["stm32n6_ram_fp32_est"] == "yes" else "no",
            "fits_pico2": "yes" if s["pico2_flash_fp32"] == "yes" and s["pico2_ram_fp32_est"] == "yes" else "no",
            "deployable": "ref", "notes": note,
        })
    return rows


def build_summary():
    base_pred = predictions("fp32_baseline")
    deploy = None
    if (OUT / "deploy" / "deploy_report.csv").exists():
        deploy = pd.read_csv(OUT / "deploy" / "deploy_report.csv").set_index("model")
    rows = []
    for key, label, rel, family, deployable in ROWS:
        m = load_metrics(rel)
        if m is None:
            continue
        theoretical = m.get("file_size_bytes") is None
        size_kb = (m["weight_bytes_dense"] if theoretical else m["file_size_bytes"]) / 1024
        row = {
            "key": key, "method": label, "family": family,
            "macro_f1": m["macro_f1"],
            "macro_f1_ci95_lo": m["macro_f1_ci95_patient_bootstrap"][0],
            "macro_f1_ci95_hi": m["macro_f1_ci95_patient_bootstrap"][1],
            "accuracy": m["accuracy"], "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "params_nonzero": m["params_nonzero"], "params_total": m["params_total"],
            "size_kb": size_kb,
            "size_basis": "theoretical params x bits / 8" if theoretical else "ONNX file",
            "size_kb_sparse_theoretical": m["weight_bytes_sparse_theoretical"] / 1024,
            "flops": m["flops"], "flops_sparse_theoretical": m["flops_sparse_theoretical"],
            "bops": m["bops"], "bops_sparse_theoretical": m["bops_sparse_theoretical"],
            "host_latency_ms_onnxruntime": m.get("host_cpu_latency_ms_onnxruntime_1thread"),
            "deployable": deployable, "notes": NOTES.get(key, ""),
        }
        pred = predictions(rel)
        if pred is not None and base_pred is not None and key != "fp32_baseline":
            lo, hi = patient_bootstrap(pred["label"].to_numpy(), pred["pred"].to_numpy(),
                                       pred["patient_id"].to_numpy(),
                                       p_ref=base_pred["pred"].to_numpy())
            row["delta_macro_f1_vs_fp32"] = m["macro_f1"] - rows[0]["macro_f1"]
            row["delta_ci95_lo"], row["delta_ci95_hi"] = lo, hi
        if deploy is not None and key in deploy.index:
            d = deploy.loc[key]
            row["flash_kb_est"] = d["flash_weights_kb_est"]
            row["ram_kb_est"] = d["ram_peak_kb_est"]
            row["fits_stm32n6"] = "yes" if d["fits_stm32n6_flash_64mb"] and d["fits_stm32n6_sram_4200kb"] else "no"
            row["fits_pico2"] = "yes" if d["fits_pico2_flash_4mb"] and d["fits_pico2_sram_520kb"] else "no"
        elif m.get("format") == "onnx" and m.get("artifact"):
            from deploy_prep import estimate_memory
            mem = estimate_memory(C.ROOT / m["artifact"])
            row["flash_kb_est"] = mem["flash_weights_kb_est"]
            row["ram_kb_est"] = mem["ram_peak_kb_est"]
            row["fits_stm32n6"] = "yes" if mem["ram_peak_kb_est"] < 4.2 * 1024 else "no"
            row["fits_pico2"] = ("yes" if mem["ram_peak_kb_est"] < 520
                                 and mem["flash_weights_kb_est"] < 4096 else "no")
        for k in ("flash_kb_total", "moe_note"):
            if k in m:
                row[k] = m[k]
        rows.append(row)
    rows.extend(reference_rows())
    df = pd.DataFrame(rows)

    # measurements you fill in by hand
    lat_path = OUT / "measured_latency.csv"
    if not lat_path.exists():
        tmpl = pd.DataFrame([{"key": r["key"], "target": t, "latency_ms": "",
                              "flash_kb_measured": "", "ram_kb_measured": "", "notes": ""}
                             for r in rows if r["deployable"] == "y" for t in TARGETS])
        tmpl.to_csv(lat_path, index=False)
    lat = pd.read_csv(lat_path)
    for t in TARGETS:
        sub = lat[lat["target"] == t].set_index("key")
        df[f"latency_ms_{t}"] = df["key"].map(pd.to_numeric(sub["latency_ms"], errors="coerce"))
        df[f"energy_est_mj_{t}"] = df[f"latency_ms_{t}"] * POWER_MW[t] / 1000.0
    for col in ("flash_kb_measured", "ram_kb_measured"):
        sub = lat[lat["target"] == "stm32n6_npu"].set_index("key")
        df[f"{col}_stm32n6"] = df["key"].map(pd.to_numeric(sub[col], errors="coerce"))

    order = ["key", "method", "family", "deployable", "macro_f1", "macro_f1_ci95_lo",
             "macro_f1_ci95_hi", "delta_macro_f1_vs_fp32", "delta_ci95_lo", "delta_ci95_hi",
             "accuracy", "sensitivity", "specificity", "params_nonzero", "params_total",
             "size_kb", "size_basis", "size_kb_sparse_theoretical", "flops",
             "flops_sparse_theoretical", "bops", "bops_sparse_theoretical",
             "flash_kb_est", "ram_kb_est", "flash_kb_measured_stm32n6",
             "ram_kb_measured_stm32n6", "fits_stm32n6", "fits_pico2"]
    order += [f"latency_ms_{t}" for t in TARGETS] + [f"energy_est_mj_{t}" for t in TARGETS]
    order += ["host_latency_ms_onnxruntime", "flash_kb_total", "notes"]
    df = df[[c for c in order if c in df.columns]]
    df.to_csv(OUT / "summary.csv", index=False, float_format="%.6g")
    return df


PAIRS = [  # (a, b): paired patient-bootstrap CI of macro-F1(a) - macro-F1(b)
    ("geta_int8", "prune50_nolstm_int8"), ("geta_int8", "prune50_int8"),
    ("geta_int8", "prune0_int8"), ("hybrid_prune_qat", "prune50_int8"),
    ("hybrid_prune_qat", "int8_ptq"), ("hybrid_prune_qat", "prune0_int8"),
    ("prune70_int8", "prune0_int8"), ("hybrid_moe", "hybrid_prune_qat"),
    ("hybrid_moe", "prune0_int8"), ("geta_mixed", "geta_int8"),
]


def pairwise():
    """Head-to-head comparisons on the same test chunks (joint vs sequential etc.)."""
    from evaluate import _macro_f1
    rel = {k: r for k, _, r, _, _ in ROWS}
    rows = []
    for a, b in PAIRS:
        pa, pb = predictions(rel[a]), predictions(rel[b])
        if pa is None or pb is None:
            continue
        y, g = pa["label"].to_numpy(), pa["patient_id"].to_numpy()
        lo, hi = patient_bootstrap(y, pa["pred"].to_numpy(), g, p_ref=pb["pred"].to_numpy())
        d = _macro_f1(y, pa["pred"].to_numpy()) - _macro_f1(y, pb["pred"].to_numpy())
        rows.append({"a": a, "b": b, "macro_f1_a_minus_b": d, "ci95_lo": lo, "ci95_hi": hi,
                     "ci_excludes_zero": bool(lo > 0 or hi < 0),
                     "prediction_agreement": float((pa["pred"] == pb["pred"]).mean())})
    out = pd.DataFrame(rows)
    out.round(4).to_csv(OUT / "pairwise_comparisons.csv", index=False)
    return out


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FAMILY = {  # fixed categorical order; marker shape is the secondary encoding
    "baseline": ("#257de0", "o", "Baseline / PTQ"),
    "sequential": ("#f47230", "s", "Sequential prune -> INT8"),
    "joint-geta": ("#00b894", "^", "GETA (joint)"),
    "joint-hybrid": ("#6a4ce2", "D", "Hybrid Compression"),
    "reference": ("#8a8a8a", "X", "Reference models (not compressed)"),
}
SHORT = {
    "fp32_baseline": "FP32", "int8_ptq": "INT8 PTQ", "prune30_int8": "Prune 30%",
    "prune0_int8": "Fine-tune only",
    "prune50_int8": "Prune 50%", "prune70_int8": "Prune 70%",
    "prune50_nolstm_int8": "Prune 50% (no LSTM)", "geta_mixed": "GETA-mixed*",
    "geta_mixed_as_int8": "GETA-mixed as INT8", "geta_int8": "GETA-INT8",
    "hybrid_prune_qat": "Hybrid prune+QAT", "hybrid_moe": "Hybrid MoE*",
    "efficientat_icbhi": "EfficientAT", "resnet_icbhi": "ResNet18", "ast_icbhi": "AST",
}


def _style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(fig, families, extra=()):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=FAMILY[f][1], color="none", markerfacecolor=FAMILY[f][0],
                markeredgecolor="white", markersize=9, label=FAMILY[f][2]) for f in families]
    h += list(extra)
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.045, 0.0), frameon=False,
               fontsize=8.5, labelcolor=INK2, ncol=4, columnspacing=1.6, handletextpad=0.4)


def plot_pareto(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(11, 6.6), dpi=160)
    _style(ax)
    ax.set_xscale("log")
    ax.axhline(0.5, color=AXIS, linewidth=1, linestyle=(0, (2, 3)))
    ax.text(1.02e6, 0.503, "chance = 0.50", color=INK2, fontsize=8, ha="right", va="bottom")
    for label, kb in FLASH_LIMIT_KB.items():
        ax.axvline(kb, color=INK2, linewidth=1.2, linestyle="--")
        ax.text(kb * 0.93, 0.385, label, rotation=90, color=INK2, fontsize=8.5,
                ha="right", va="bottom")

    # label anchor (size_kb, macro_f1) in data coordinates, placed by hand so the
    # crowded 40-600 KB cluster stays readable; a thin leader ties label to point
    spots = {
        "prune70_int8": (30, 0.625), "geta_mixed": (46, 0.655),
        "geta_int8": (150, 0.632), "hybrid_prune_qat": (250, 0.588),
        "prune50_int8": (30, 0.512), "prune50_nolstm_int8": (30, 0.468),
        "prune30_int8": (86, 0.490), "geta_mixed_as_int8": (120, 0.447),
        "int8_ptq": (250, 0.512), "fp32_baseline": (700, 0.520),
        "hybrid_moe": (760, 0.640), "prune0_int8": (300, 0.468),
        "efficientat_icbhi": (7000, 0.482), "resnet_icbhi": (11000, 0.668),
        "ast_icbhi": (120000, 0.470),
    }
    for _, r in df.iterrows():
        color, marker, _ = FAMILY[r["family"]]
        hollow = r["deployable"] == "n"
        if pd.notna(r.get("macro_f1_ci95_lo")):
            ax.plot([r["size_kb"]] * 2, [r["macro_f1_ci95_lo"], r["macro_f1_ci95_hi"]],
                    color=color, linewidth=1, alpha=0.3, zorder=2)
        ax.scatter(r["size_kb"], r["macro_f1"], s=95, marker=marker, zorder=4,
                   facecolor="white" if hollow else color, edgecolor=color if hollow else "white",
                   linewidth=2 if hollow else 1.5)
        lx, ly = spots.get(r["key"], (r["size_kb"] * 1.15, r["macro_f1"] + 0.02))
        ax.annotate(f"{SHORT.get(r['key'], r['key'])}  {r['macro_f1']:.3f}",
                    (r["size_kb"], r["macro_f1"]), xytext=(lx, ly), textcoords="data",
                    fontsize=8.5, color=INK, ha="left", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.9,
                                    shrinkA=0, shrinkB=5))

    ax.set_xlim(25, 1.1e6)
    ax.set_ylim(0.38, 0.74)
    ax.set_xticks([32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 262144, 1048576])
    ax.set_xticklabels(["32 KB", "64 KB", "128 KB", "256 KB", "512 KB", "1 MB", "4 MB",
                        "16 MB", "64 MB", "256 MB", "1 GB"])
    ax.minorticks_off()
    ax.set_xlabel("Model size (log scale). ONNX file for lean variants; params x 4 bytes "
                  "for reference models", color=INK2, fontsize=9.5)
    ax.set_ylabel("Test macro-F1 (871 chunks, 19 patients)", color=INK2, fontsize=9.5)
    fig.suptitle("Compression shrinks lean_icbhi up to 14x; accuracy differences are inside the noise",
                 x=0.045, y=0.975, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.045, 0.918, "Scored on results/lean_icbhi/test_split.csv. Vertical bars: "
             "patient-clustered 95% bootstrap CI. Hollow marker / *: not deployable as-is, "
             "size is theoretical.", fontsize=8.8, color=INK2)
    fams = [f for f in FAMILY if f in set(df["family"])]
    extra = [Line2D([], [], marker="o", color="none", markerfacecolor="white",
                    markeredgecolor=INK2, markeredgewidth=2, markersize=8,
                    label="Hollow = not deployable as-is"),
             Line2D([], [], color=INK2, linestyle="--", linewidth=1.2,
                    label="Board flash limit")]
    _legend(fig, fams, extra)
    fig.tight_layout(rect=(0, 0.075, 1, 0.905))
    fig.savefig(OUT / "pareto.png", facecolor="white")
    plt.close(fig)


def _spread_labels(ax, pts, min_gap_px=27):
    """Direct labels to the right of each point, pushed apart vertically."""
    fig = ax.figure
    fig.canvas.draw()
    disp = [ax.transData.transform((x, y)) for x, y, _ in pts]
    order = sorted(range(len(disp)), key=lambda i: disp[i][1])
    ys = [disp[i][1] for i in order]
    for _ in range(200):
        moved = False
        for k in range(1, len(ys)):
            if ys[k] - ys[k - 1] < min_gap_px:
                shift = (min_gap_px - (ys[k] - ys[k - 1])) / 2
                ys[k - 1] -= shift
                ys[k] += shift
                moved = True
        if not moved:
            break
    px_to_pt = 72.0 / fig.dpi
    for rank, i in enumerate(order):
        off = (ys[rank] - disp[i][1]) * px_to_pt
        ax.annotate(pts[i][2], pts[i][:2], xytext=(12, off), textcoords="offset points",
                    fontsize=7.5, color=INK, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8,
                                    shrinkA=0, shrinkB=4) if abs(off) > 3 else None)


def plot_theory_vs_latency(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[df["deployable"] == "y"].copy()   # only models that can be flashed
    measured = [t for t in TARGETS if d[f"latency_ms_{t}"].notna().any()]
    if measured:
        series = [(f"latency_ms_{t}", t) for t in measured]
        subtitle = "Measured on-device latency from measured_latency.csv."
    else:
        series = [("host_latency_ms_onnxruntime", "host proxy")]
        subtitle = ("NO BOARD MEASUREMENTS YET. y-axis is desktop ONNX Runtime latency "
                    "(1 thread): a host proxy only, where INT8 QDQ graphs run slower than "
                    "FP32. Fill measured_latency.csv and re-run.")
    metrics = [("flops", "FLOPs executed (dense), millions"),
               ("flops_sparse_theoretical", "FLOPs counting nonzero weights only, millions"),
               ("bops", "BOPs (FP32-equivalent), millions")]
    h = 4.1 * len(series) + 1.5
    fig, axes = plt.subplots(len(series), len(metrics), dpi=160, squeeze=False,
                             figsize=(5.0 * len(metrics), h))
    fig.suptitle("Do theoretical savings predict latency?", x=0.03, y=1 - 0.22 / h,
                 ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.03, 1 - 0.62 / h, subtitle, fontsize=8.8, color=INK2)
    fig.tight_layout(rect=(0, 0.55 / h, 1, 1 - 0.8 / h), w_pad=2.5)
    for i, (col, tname) in enumerate(series):
        for j, (mcol, mlabel) in enumerate(metrics):
            ax = axes[i][j]
            _style(ax)
            sub = d[d[col].notna() & d[mcol].notna()]
            pts = []
            for _, r in sub.iterrows():
                color, marker, _ = FAMILY[r["family"]]
                ax.scatter(r[mcol] / 1e6, r[col], s=70, marker=marker, facecolor=color,
                           edgecolor="white", linewidth=1.5, zorder=3)
                pts.append((r[mcol] / 1e6, r[col], SHORT.get(r["key"], r["key"])))
            xmax = max([q[0] for q in pts] + [1.0])
            ymax = max([q[1] for q in pts] + [1.0])
            ax.set_xlim(0, xmax * 1.55)
            ax.set_ylim(0, ymax * 1.45)
            if pts:
                _spread_labels(ax, pts)
            if len(sub) >= 3 and sub[mcol].nunique() > 1:
                rho = sub[[mcol, col]].corr(method="spearman").iloc[0, 1]
                ax.text(0.03, 0.94, f"Spearman rho = {rho:.2f} (n = {len(sub)})",
                        transform=ax.transAxes, ha="left", fontsize=8, color=INK2)
            ax.set_xlabel(mlabel, color=INK2, fontsize=9)
            ax.set_ylabel(f"Latency, ms ({tname})" if j == 0 else "", color=INK2, fontsize=9)
    fams = [f for f in FAMILY if f in set(d["family"])]
    _legend(fig, fams)
    fig.savefig(OUT / "theory_vs_latency.png", facecolor="white")
    plt.close(fig)


def main():
    df = build_summary()
    plot_pareto(df)
    plot_theory_vs_latency(df)
    show = df[["method", "deployable", "macro_f1", "accuracy", "sensitivity", "specificity",
               "params_nonzero", "size_kb", "flops", "bops", "flash_kb_est", "ram_kb_est"]].copy()
    show["flops"] = (show["flops"] / 1e6).round(2)
    show["bops"] = (show["bops"] / 1e6).round(2)
    with pd.option_context("display.width", 250, "display.max_colwidth", 44):
        print(show.round(3).to_string(index=False))
    print()
    print(pairwise().round(3).to_string(index=False))
    print("\nwrote summary.csv, pairwise_comparisons.csv, pareto.png, "
          "theory_vs_latency.png in", OUT)


if __name__ == "__main__":
    main()
