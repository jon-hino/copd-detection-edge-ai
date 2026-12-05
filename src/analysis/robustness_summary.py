"""Robustness tables: per-dataset scores, training seeds, leave-one-dataset-out,
and distilled vs plain ResNet18 under the same compression recipe.

    python src/analysis/robustness_summary.py            (after scripts/run_robustness.bat)
    python src/analysis/robustness_summary.py --smoke    (tiny *_smoke runs)

Runs that are missing are skipped and listed at the end. For every FP32 run it
scores, it writes predictions_test.csv next to that run's test_metrics.json;
nothing else in an existing run folder is touched.

Writes results/robustness/ (results/robustness/_smoke/ with --smoke):
    runs_by_dataset.csv         every FP32 run, pooled and per source dataset
    seeds.csv                   plain vs distilled ResNet18 over training seeds
    lodo.csv                    leave-one-dataset-out vs in-distribution scores
    compression_by_dataset.csv  every compressed model, pooled and per dataset
    distilled_vs_plain.csv      same compression recipe on both ResNets, paired

Intervals are 95% patient-clustered bootstraps (2000 resamples, seed 0), the
same procedure as src/compression/evaluate.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_processing.dataset import HOLDOUT_DATASETS, RespiratoryDataset
from training.distill import build_model
from training.train import forward_batch

RESULTS = Path("results")
SEEDS = [42, 0, 1, 2, 3]            # 42 is the original pair of runs
SMOKE_SEEDS = [0]
N_BOOT = 2000
SUBSETS = ["ALL", *HOLDOUT_DATASETS.values()]

# (label, model kind) -> run name; filled in by run_names()
COMPRESSION_SOURCES = [
    ("distilled", "resnet_distilled_combined", "compression_resnet_distilled_combined"),
    ("plain", "resnet_combined", "compression_resnet_combined"),
]
COMPRESSION_CONFIGS = [  # key, folder holding predictions_test.csv and metrics.json
    ("fp32_baseline", "fp32_baseline"),
    ("int8_ptq", "int8_ptq"),
    ("prune0_int8", "prune0_int8"),
    ("prune30_int8", "prune30_int8"),
    ("prune50_int8", "prune50_int8"),
    ("prune70_int8", "prune70_int8"),
    ("hybrid_prune_qat", "hybrid_prune_qat"),
    ("geta_int8", "geta_int8"),
    ("geta_mixed", "geta_mixed"),
    ("geta_mixed_as_int8", "geta_mixed/as_int8"),
]

missing = []


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def macro_f1(y, p):
    f = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c))
        d = 2 * tp + np.sum((p == c) & (y != c)) + np.sum((p != c) & (y == c))
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def auroc(y, score):
    """Mann-Whitney AUROC (ties averaged); NaN when a class is absent."""
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def patient_resamples(groups, n_boot=N_BOOT, seed=0):
    """Yields row-index arrays, each a resample of whole patients."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    for _ in range(n_boot):
        yield np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])


def interval(stats):
    stats = np.asarray(stats, dtype=float)
    stats = stats[~np.isnan(stats)]
    if len(stats) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def score(df):
    """Metrics of one prediction table (columns label, pred, prob1, patient_group)."""
    y, p = df["label"].to_numpy(), df["pred"].to_numpy()
    s, g = df["prob1"].to_numpy(), df["patient_group"].to_numpy()
    lo, hi = interval([macro_f1(y[i], p[i]) for i in patient_resamples(g)])
    pos = float(y.mean())
    return {
        "n": len(y), "patients": int(len(np.unique(g))), "positive_rate": pos,
        "majority_class_accuracy": max(pos, 1 - pos),
        "accuracy": float((y == p).mean()),
        "macro_f1": macro_f1(y, p), "macro_f1_ci95_lo": lo, "macro_f1_ci95_hi": hi,
        "auroc": auroc(y, s),
        "sensitivity": float(p[y == 1].mean()) if (y == 1).any() else float("nan"),
        "specificity": float(1 - p[y == 0].mean()) if (y == 0).any() else float("nan"),
    }


def subsets(df):
    """Yields (subset name, rows) for the pooled test set and each source dataset."""
    yield "ALL", df
    for name in HOLDOUT_DATASETS.values():
        part = df[df["dataset_name"] == name]
        if len(part):
            yield name, part


# ----------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------
def test_split(run):
    return pd.read_csv(RESULTS / run / "test_split.csv", dtype={"patient_id": str})


@torch.no_grad()
def predict(run):
    """Test-split predictions of a finished FP32 run (cached in the run folder)."""
    run_dir = RESULTS / run
    if not (run_dir / "best_model.pt").exists() or not (run_dir / "test_metrics.json").exists():
        missing.append(run)
        return None
    split = test_split(run)
    cache = run_dir / "predictions_test.csv"
    if cache.exists() and cache.stat().st_mtime > (run_dir / "best_model.pt").stat().st_mtime:
        out = pd.read_csv(cache, dtype={"patient_id": str})
        if out["chunk_name"].tolist() == split["chunk_name"].tolist():
            return out

    with open(run_dir / "config.json") as f:
        model_name = json.load(f)["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location="cpu",
                                     weights_only=True))
    model = model.to(device).eval()
    loader = DataLoader(RespiratoryDataset(split, model_name), batch_size=32,
                        shuffle=False, num_workers=0)
    probs = []
    for batch in loader:
        logits, _ = forward_batch(model, batch, device)
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    prob1 = torch.cat(probs).numpy()
    del model
    torch.cuda.empty_cache()

    out = split[["chunk_name", "patient_group", "dataset_name", "label"]].copy()
    out["pred"] = (prob1 > 0.5).astype(int)
    out["prob1"] = prob1
    out.to_csv(cache, index=False)

    with open(run_dir / "test_metrics.json") as f:
        saved = json.load(f)["macro_f1"]
    now = macro_f1(out["label"].to_numpy(), out["pred"].to_numpy())
    flag = "" if abs(now - saved) < 0.005 else "   <-- differs from test_metrics.json"
    print(f"scored {run}: macro-F1 {now:.4f} (test_metrics.json {saved:.4f}){flag}")
    return out


def compressed_predictions(base_run, comp_dir, rel):
    """Predictions of one compressed model, with dataset and patient columns."""
    folder = comp_dir / rel
    for cand in (folder / "predictions_test.csv", folder / "sim" / "predictions_test.csv"):
        if cand.exists():
            pred = pd.read_csv(cand, dtype={"patient_id": str})
            break
    else:
        return None
    split = test_split(base_run)[["chunk_name", "patient_group", "dataset_name"]]
    assert split["chunk_name"].is_unique, base_run
    out = pred.merge(split, on="chunk_name", how="left", validate="one_to_one")
    assert out["dataset_name"].notna().all(), f"{folder}: chunks not in {base_run} test split"
    return out


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def runs_by_dataset(runs):
    rows = []
    for role, run in runs:
        pred = predict(run)
        if pred is None:
            continue
        for name, part in subsets(pred):
            rows.append({"run": run, "role": role, "subset": name, **score(part)})
    return pd.DataFrame(rows)


def seeds_table(seeds, suffix):
    """Plain vs distilled ResNet18 on the same split, one row per seed and subset.

    The summary rows give the mean and standard deviation over seeds, and a
    paired patient bootstrap of the seed-averaged difference (distilled - plain).
    """
    pairs = []
    for seed in seeds:
        tag = "" if seed == 42 and not suffix else f"_s{seed}{suffix}"
        plain, dist = predict(f"resnet_combined{tag}"), predict(f"resnet_distilled_combined{tag}")
        if plain is None or dist is None:
            continue
        if plain["chunk_name"].tolist() != dist["chunk_name"].tolist():
            print(f"seed {seed}: plain and distilled runs use different test chunks, skipped")
            continue
        pairs.append((seed, plain, dist))
    if not pairs:
        return pd.DataFrame()

    rows = []
    for subset in SUBSETS:
        per_seed = []
        for seed, plain, dist in pairs:
            keep = (plain["dataset_name"] == subset).to_numpy() if subset != "ALL" \
                else np.ones(len(plain), dtype=bool)
            if not keep.any():
                continue
            y = plain["label"].to_numpy()[keep]
            g = plain["patient_group"].to_numpy()[keep]
            a = (plain["pred"].to_numpy()[keep], plain["prob1"].to_numpy()[keep])
            b = (dist["pred"].to_numpy()[keep], dist["prob1"].to_numpy()[keep])
            per_seed.append((y, g, a, b))
            rows.append({
                "subset": subset, "seed": seed,
                "plain_macro_f1": macro_f1(y, a[0]), "distilled_macro_f1": macro_f1(y, b[0]),
                "plain_auroc": auroc(y, a[1]), "distilled_auroc": auroc(y, b[1]),
            })
        if not per_seed:
            continue
        block = pd.DataFrame([r for r in rows if r["subset"] == subset])
        cols = ["plain_macro_f1", "distilled_macro_f1", "plain_auroc", "distilled_auroc"]
        mean = {"subset": subset, "seed": "mean", **block[cols].mean().to_dict()}
        std = {"subset": subset, "seed": "std", **block[cols].std(ddof=1).to_dict()}

        # every seed shares the test chunks, so one resample of patients serves all
        y, g = per_seed[0][0], per_seed[0][1]
        d_f1, d_auc = [], []
        for i in patient_resamples(g):
            d_f1.append(np.mean([macro_f1(y[i], b[0][i]) - macro_f1(y[i], a[0][i])
                                 for _, _, a, b in per_seed]))
            d_auc.append(np.mean([auroc(y[i], b[1][i]) - auroc(y[i], a[1][i])
                                  for _, _, a, b in per_seed]))
        mean["macro_f1_diff_ci95_lo"], mean["macro_f1_diff_ci95_hi"] = interval(d_f1)
        mean["auroc_diff_ci95_lo"], mean["auroc_diff_ci95_hi"] = interval(d_auc)
        rows += [mean, std]

    out = pd.DataFrame(rows)
    out["macro_f1_diff"] = out["distilled_macro_f1"] - out["plain_macro_f1"]
    out["auroc_diff"] = out["distilled_auroc"] - out["plain_auroc"]
    out.loc[out["seed"] == "std", ["macro_f1_diff", "auroc_diff"]] = np.nan
    for subset in out["subset"].unique():       # std of the per-seed differences
        block = out[(out["subset"] == subset) & ~out["seed"].isin(["mean", "std"])]
        sel = (out["subset"] == subset) & (out["seed"] == "std")
        out.loc[sel, "macro_f1_diff"] = block["macro_f1_diff"].std(ddof=1)
        out.loc[sel, "auroc_diff"] = block["auroc_diff"].std(ddof=1)
    return out


def lodo_table(suffix):
    """Score on a dataset never seen in training, next to the in-distribution
    score on that dataset's test patients from the matching combined run."""
    kinds = [("teacher_ast", "ast_pretrained_lodo_{h}", "ast_pretrained_combined"),
             ("resnet_plain", "resnet_lodo_{h}", "resnet_combined"),
             ("resnet_distilled", "resnet_distilled_lodo_{h}", "resnet_distilled_combined")]
    rows = []
    for holdout, folder in HOLDOUT_DATASETS.items():
        for kind, pattern, reference in kinds:
            pred = predict(pattern.format(h=holdout) + suffix)
            if pred is None:
                continue
            row = {"holdout": holdout, "model": kind,
                   **{f"lodo_{k}": v for k, v in score(pred).items()}}
            ref = predict(reference)
            if ref is not None:
                ref = ref[ref["dataset_name"] == folder]
                if len(ref):
                    row.update({f"in_distribution_{k}": v for k, v in score(ref).items()})
                    row["macro_f1_drop"] = row["in_distribution_macro_f1"] - row["lodo_macro_f1"]
                    row["auroc_drop"] = row["in_distribution_auroc"] - row["lodo_auroc"]
            rows.append(row)
    return pd.DataFrame(rows)


def compression_tables(smoke):
    by_dataset, loaded = [], {}
    for label, base_run, comp in COMPRESSION_SOURCES:
        comp_dir = RESULTS / comp / ("_smoke" if smoke else "")
        for key, rel in COMPRESSION_CONFIGS:
            pred = compressed_predictions(base_run, comp_dir, rel) if comp_dir.exists() else None
            if pred is None:
                missing.append(f"{comp_dir.as_posix()}/{rel}")
                continue
            size_kb = float("nan")
            if (comp_dir / rel / "metrics.json").exists():
                with open(comp_dir / rel / "metrics.json") as f:
                    m = json.load(f)
                size = m.get("file_size_bytes") or m.get("weight_bytes_dense")
                size_kb = size / 1024 if size else float("nan")
            loaded[(label, key)] = (pred, size_kb)
            for name, part in subsets(pred):
                by_dataset.append({"source": label, "config": key, "size_kb": size_kb,
                                   "subset": name, **score(part)})

    paired = []
    for key, _ in COMPRESSION_CONFIGS:
        if ("distilled", key) not in loaded or ("plain", key) not in loaded:
            continue
        (dist, dist_kb), (plain, plain_kb) = loaded[("distilled", key)], loaded[("plain", key)]
        plain = plain.set_index("chunk_name").loc[dist["chunk_name"]].reset_index()
        for subset in SUBSETS:
            keep = (dist["dataset_name"] == subset).to_numpy() if subset != "ALL" \
                else np.ones(len(dist), dtype=bool)
            if not keep.any():
                continue
            y, g = dist["label"].to_numpy()[keep], dist["patient_group"].to_numpy()[keep]
            pd_, pp = dist["pred"].to_numpy()[keep], plain["pred"].to_numpy()[keep]
            sd, sp = dist["prob1"].to_numpy()[keep], plain["prob1"].to_numpy()[keep]
            lo, hi = interval([macro_f1(y[i], pd_[i]) - macro_f1(y[i], pp[i])
                               for i in patient_resamples(g)])
            paired.append({
                "config": key, "subset": subset, "n": int(keep.sum()),
                "patients": int(len(np.unique(g))),
                "distilled_size_kb": dist_kb, "plain_size_kb": plain_kb,
                "distilled_macro_f1": macro_f1(y, pd_), "plain_macro_f1": macro_f1(y, pp),
                "macro_f1_diff": macro_f1(y, pd_) - macro_f1(y, pp),
                "macro_f1_diff_ci95_lo": lo, "macro_f1_diff_ci95_hi": hi,
                "ci_excludes_zero": bool(lo > 0 or hi < 0),
                "distilled_auroc": auroc(y, sd), "plain_auroc": auroc(y, sp),
            })
    return pd.DataFrame(by_dataset), pd.DataFrame(paired)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    suffix = "_smoke" if a.smoke else ""
    out = RESULTS / "robustness" / ("_smoke" if a.smoke else "")
    out.mkdir(parents=True, exist_ok=True)

    seeds = SMOKE_SEEDS if a.smoke else SEEDS
    runs = [("teacher_ast", "ast_pretrained_combined"), ("resnet_plain", "resnet_combined"),
            ("resnet_distilled", "resnet_distilled_combined")]
    for seed in seeds:
        if seed == 42 and not a.smoke:
            continue
        runs += [("resnet_plain", f"resnet_combined_s{seed}{suffix}"),
                 ("resnet_distilled", f"resnet_distilled_combined_s{seed}{suffix}")]
    for holdout in HOLDOUT_DATASETS:
        runs += [("teacher_ast", f"ast_pretrained_lodo_{holdout}{suffix}"),
                 ("resnet_plain", f"resnet_lodo_{holdout}{suffix}"),
                 ("resnet_distilled", f"resnet_distilled_lodo_{holdout}{suffix}")]

    comp_by_dataset, paired = compression_tables(a.smoke)
    tables = {
        "runs_by_dataset.csv": runs_by_dataset(runs),
        "seeds.csv": seeds_table(seeds, suffix),
        "lodo.csv": lodo_table(suffix),
        "compression_by_dataset.csv": comp_by_dataset,
        "distilled_vs_plain.csv": paired,
    }
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.max_rows", 400):
        for name, df in tables.items():
            df.to_csv(out / name, index=False, float_format="%.5g")
            print(f"\n=== {name} ({len(df)} rows) ===")
            if len(df):
                print(df.round(3).to_string(index=False))

    print("\nwrote", ", ".join(tables), "in", out)
    if missing:
        print("\nNOT FOUND (skipped):")
        for m in sorted(set(missing)):
            print("  ", m)


if __name__ == "__main__":
    main()
