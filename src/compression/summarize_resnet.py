"""ResNet18: summary table, pairwise comparisons, plots, LEAN-vs-ResNet table.

    python src/compression/summarize_resnet.py           # re-run any time
    python src/compression/summarize_resnet.py --smoke   # on the _smoke outputs

Reuses summarize.py (same columns, same bootstrap) with the ResNet row set.
Reads   results/compression_resnet/<method>/metrics.json, deploy/deploy_report.csv,
        measured_latency.csv (template created once; fill in from the board),
        results/compression/summary.csv (LEAN, read only)
Writes  results/compression_resnet/summary.csv, pairwise_comparisons.csv,
        pareto.png, theory_vs_latency.png, lean_vs_resnet.csv
"""
import os
import sys

os.environ.setdefault("COMPRESSION_MODEL", "resnet")

import pandas as pd  # noqa: E402

import common as C  # noqa: E402

if "--smoke" in sys.argv:
    C.enable_smoke()

import summarize as S  # noqa: E402  (binds S.OUT to C.OUT_ROOT at import)
from evaluate import _macro_f1, patient_bootstrap  # noqa: E402

OUT = S.OUT
LEAN_SUMMARY = C.ROOT / "results" / "compression" / "summary.csv"
PARETO_TITLE = ("Sequential pruning shrinks ResNet18 up to 42x; neither joint method "
                "improves on it as INT8")

S.ROWS = [
    ("fp32_baseline", "FP32 ResNet18 baseline", "fp32_baseline", "baseline", "y"),
    ("int8_ptq", "INT8 PTQ", "int8_ptq", "baseline", "y"),
    ("prune0_int8", "Fine-tune only -> INT8 (control, no pruning)", "prune0_int8",
     "sequential", "y"),
    ("prune30_int8", "Prune 30% -> INT8", "prune30_int8", "sequential", "y"),
    ("prune50_int8", "Prune 50% -> INT8", "prune50_int8", "sequential", "y"),
    ("prune70_int8", "Prune 70% -> INT8", "prune70_int8", "sequential", "y"),
    ("geta_mixed", "GETA-mixed (4-8 bit)", "geta_mixed", "joint-geta", "n"),
    ("geta_mixed_as_int8", "GETA-mixed forced into INT8", "geta_mixed/as_int8",
     "joint-geta", "y"),
    ("geta_int8", "GETA-INT8", "geta_int8", "joint-geta", "y"),
    ("hybrid_prune_qat", "Hybrid (prune+QAT)", "hybrid_prune_qat", "joint-hybrid", "y"),
]
S.NOTES = {
    "fp32_baseline": "FP32 ONNX, scored on CPU: differs from the GPU-scored "
                     "test_metrics.json by one borderline chunk",
    "int8_ptq": "every weight-bearing layer is INT8",
    "prune0_int8": "control: same fine-tuning recipe as the pruned models, nothing "
                   "removed; isolates the effect of the extra fine-tuning",
    "geta_mixed": "NOT deployable as-is: per-layer sub-8-bit weights from a learned "
                  "non-linear quantizer; accuracy from GETA fake-quant simulation; size "
                  "theoretical (params x bits / 8)",
    "geta_mixed_as_int8": "what you would flash: sub-8-bit size advantage is lost",
    "geta_int8": "GETA's construct_subnet() output does not run; zeroed channels "
                 "sliced with torch-pruning; learned input clips kept as ONNX Clip",
    "hybrid_prune_qat": "unstructured sparsity: dense kernels still execute/store every "
                        "zero; only *_sparse_theoretical shrinks",
}
# predictions used only for pairwise comparisons (not summary rows)
EXTRA_REL = {"geta_int8_sim": "geta_int8/sim", "fp32_torch_gpu": "fp32_baseline/torch"}
PAIRS = [  # (a, b): paired patient-bootstrap CI of macro-F1(a) - macro-F1(b)
    ("int8_ptq", "fp32_baseline"), ("prune0_int8", "int8_ptq"),
    ("prune30_int8", "prune0_int8"), ("prune50_int8", "prune0_int8"),
    ("prune70_int8", "prune0_int8"),
    ("geta_int8", "prune70_int8"),
    ("geta_int8", "prune50_int8"), ("geta_int8", "prune30_int8"),
    ("geta_int8", "prune0_int8"), ("geta_int8", "int8_ptq"),
    ("hybrid_prune_qat", "prune50_int8"), ("hybrid_prune_qat", "prune0_int8"),
    ("hybrid_prune_qat", "int8_ptq"),
    ("geta_int8", "geta_int8_sim"), ("geta_mixed", "geta_int8"),
    ("geta_mixed_as_int8", "geta_mixed"), ("fp32_baseline", "fp32_torch_gpu"),
]
LEAN_REF = {"fp32_baseline": "LEAN FP32 [ref]", "int8_ptq": "LEAN INT8 PTQ [ref]",
            "prune70_int8": "LEAN prune 70% INT8 [ref]"}
S.SHORT.update({"lean_" + k: v.replace(" [ref]", "") for k, v in LEAN_REF.items()})


def lean_reference_rows():
    """A few LEAN rows from the earlier benchmark (same test chunks), for scale."""
    if not LEAN_SUMMARY.exists():
        return []
    lean = pd.read_csv(LEAN_SUMMARY).set_index("key")
    keep = ["macro_f1", "macro_f1_ci95_lo", "macro_f1_ci95_hi", "accuracy", "sensitivity",
            "specificity", "params_nonzero", "params_total", "size_kb", "size_basis",
            "flops", "bops", "flash_kb_est", "ram_kb_est", "fits_stm32n6", "fits_pico2"]
    rows = []
    for key, label in LEAN_REF.items():
        if key in lean.index:
            rows.append({"key": "lean_" + key, "method": label, "family": "reference",
                         **lean.loc[key, keep].to_dict(), "deployable": "ref",
                         "notes": "LEAN row copied from results/compression/summary.csv"})
    return rows


S.reference_rows = lean_reference_rows


def pairwise():
    rel = {k: r for k, _, r, _, _ in S.ROWS}
    rel.update(EXTRA_REL)
    rows = []
    for a, b in PAIRS:
        pa, pb = S.predictions(rel[a]), S.predictions(rel[b])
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


def lean_vs_resnet(df):
    """Same method on both models: accuracy change and compression ratios, each
    relative to that model's own FP32 ONNX baseline."""
    if not LEAN_SUMMARY.exists():
        return None
    lean = pd.read_csv(LEAN_SUMMARY).set_index("key")
    res = df.set_index("key")
    rows = []
    for key in [k for k, *_ in S.ROWS]:
        if key not in res.index or key not in lean.index:
            continue
        row = {"key": key}
        for tag, t in (("lean", lean), ("resnet", res)):
            r, b = t.loc[key], t.loc["fp32_baseline"]
            row.update({
                f"{tag}_macro_f1": r["macro_f1"],
                f"{tag}_ci95_lo": r["macro_f1_ci95_lo"], f"{tag}_ci95_hi": r["macro_f1_ci95_hi"],
                f"{tag}_delta_vs_fp32": r.get("delta_macro_f1_vs_fp32"),
                f"{tag}_delta_ci95_lo": r.get("delta_ci95_lo"),
                f"{tag}_delta_ci95_hi": r.get("delta_ci95_hi"),
                f"{tag}_size_kb": r["size_kb"],
                f"{tag}_size_reduction_x": b["size_kb"] / r["size_kb"],
                f"{tag}_flops_reduction_x": b["flops"] / r["flops"],
                f"{tag}_bops_reduction_x": b["bops"] / r["bops"],
            })
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "lean_vs_resnet.csv", index=False, float_format="%.5g")
    return out


def plot_pareto(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(11, 6.6), dpi=160)
    S._style(ax)
    ax.set_xscale("log")
    lo = min(0.38, float(df["macro_f1_ci95_lo"].min()) - 0.02)
    hi = max(0.76, float(df["macro_f1_ci95_hi"].max()) + 0.02)
    ax.set_xlim(25, 4.0e5)
    ax.set_ylim(lo, hi)
    ax.axhline(0.5, color=S.AXIS, linewidth=1, linestyle=(0, (2, 3)))
    ax.text(3.8e5, 0.503, "chance = 0.50", color=S.INK2, fontsize=8, ha="right", va="bottom")
    for label, kb in S.FLASH_LIMIT_KB.items():
        ax.axvline(kb, color=S.INK2, linewidth=1.2, linestyle="--")
        ax.text(kb * 0.93, lo + 0.005, label, rotation=90, color=S.INK2, fontsize=8.5,
                ha="right", va="bottom")
    pts = []
    for _, r in df.iterrows():
        color, marker, _ = S.FAMILY[r["family"]]
        hollow = r["deployable"] == "n"
        if pd.notna(r.get("macro_f1_ci95_lo")):
            ax.plot([r["size_kb"]] * 2, [r["macro_f1_ci95_lo"], r["macro_f1_ci95_hi"]],
                    color=color, linewidth=1, alpha=0.3, zorder=2)
        ax.scatter(r["size_kb"], r["macro_f1"], s=95, marker=marker, zorder=4,
                   facecolor="white" if hollow else color,
                   edgecolor=color if hollow else "white", linewidth=2 if hollow else 1.5)
        pts.append((r["size_kb"], r["macro_f1"],
                    f"{S.SHORT.get(r['key'], r['key'])}  {r['macro_f1']:.3f}"))
    S._spread_labels(ax, pts, min_gap_px=24)
    from matplotlib.text import Annotation
    for t in ax.texts:   # white backing so labels stay readable over lines
        if isinstance(t, Annotation):
            t.set_bbox(dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
            t.set_zorder(5)
    ax.set_xticks([32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 262144])
    ax.set_xticklabels(["32 KB", "64 KB", "128 KB", "256 KB", "512 KB", "1 MB", "4 MB",
                        "16 MB", "64 MB", "256 MB"])
    ax.minorticks_off()
    ax.set_xlabel("Model size (log scale): ONNX file; theoretical params x bits / 8 for "
                  "hollow markers", color=S.INK2, fontsize=9.5)
    ax.set_ylabel("Test macro-F1 (871 chunks, 19 patients)", color=S.INK2, fontsize=9.5)
    fig.suptitle(PARETO_TITLE, x=0.045, y=0.975, ha="left", fontsize=13, color=S.INK,
                 fontweight="bold")
    fig.text(0.045, 0.918, "Scored on results/resnet_icbhi/test_split.csv (same chunks as "
             "LEAN). Vertical bars: patient-clustered 95% bootstrap CI. Hollow marker / *: "
             "not deployable as-is.", fontsize=8.8, color=S.INK2)
    fams = [f for f in S.FAMILY if f in set(df["family"])]
    extra = [Line2D([], [], marker="o", color="none", markerfacecolor="white",
                    markeredgecolor=S.INK2, markeredgewidth=2, markersize=8,
                    label="Hollow = not deployable as-is"),
             Line2D([], [], color=S.INK2, linestyle="--", linewidth=1.2,
                    label="Board flash limit")]
    S._legend(fig, fams, extra)
    fig.tight_layout(rect=(0, 0.075, 1, 0.905))
    fig.savefig(OUT / "pareto.png", facecolor="white")
    plt.close(fig)


def tables_only():
    """summary.csv and pairwise_comparisons.csv for any ResNet run (COMPRESSION_RUN).

    Skips the LEAN reference rows, lean_vs_resnet.csv and both figures: those
    carry titles and comparisons written for resnet_icbhi and its test chunks.
    """
    S.reference_rows = lambda: []
    S.NOTES.pop("fp32_baseline", None)   # that note describes the resnet_icbhi run
    df = S.build_summary()
    show = df[["method", "deployable", "macro_f1", "macro_f1_ci95_lo", "macro_f1_ci95_hi",
               "sensitivity", "specificity", "params_nonzero", "size_kb", "flops", "bops",
               "flash_kb_est", "ram_kb_est", "fits_pico2"]].copy()
    show["flops"] = (show["flops"] / 1e6).round(2)
    show["bops"] = (show["bops"] / 1e6).round(2)
    with pd.option_context("display.width", 280, "display.max_colwidth", 44):
        print(show.round(3).to_string(index=False))
        print()
        print(pairwise().round(3).to_string(index=False))
    print("\nwrote summary.csv and pairwise_comparisons.csv in", OUT)


def main():
    if "--tables-only" in sys.argv:
        return tables_only()
    S.FAMILY["reference"] = ("#8a8a8a", "X", "LEAN (earlier benchmark, for scale)")
    df = S.build_summary()
    plot_pareto(df)
    S.plot_theory_vs_latency(df[df["family"] != "reference"])
    show = df[["method", "deployable", "macro_f1", "macro_f1_ci95_lo", "macro_f1_ci95_hi",
               "sensitivity", "specificity", "params_nonzero", "size_kb", "flops", "bops",
               "flash_kb_est", "ram_kb_est", "fits_pico2"]].copy()
    show["flops"] = (show["flops"] / 1e6).round(2)
    show["bops"] = (show["bops"] / 1e6).round(2)
    with pd.option_context("display.width", 280, "display.max_colwidth", 44):
        print(show.round(3).to_string(index=False))
        print()
        print(pairwise().round(3).to_string(index=False))
        cmp = lean_vs_resnet(df)
        if cmp is not None:
            print()
            print(cmp[["key", "lean_macro_f1", "resnet_macro_f1", "lean_delta_vs_fp32",
                       "resnet_delta_vs_fp32", "lean_size_reduction_x",
                       "resnet_size_reduction_x", "lean_flops_reduction_x",
                       "resnet_flops_reduction_x"]].round(3).to_string(index=False))
    print("\nwrote summary.csv, pairwise_comparisons.csv, lean_vs_resnet.csv, pareto.png, "
          "theory_vs_latency.png in", OUT)


if __name__ == "__main__":
    main()
