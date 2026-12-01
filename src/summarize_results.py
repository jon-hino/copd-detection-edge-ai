import json
from pathlib import Path

import pandas as pd


def main():

    results_dir = Path("results")
    rows = []

    # Collects results from each experiment
    for run_dir in sorted(results_dir.iterdir()):

        if not run_dir.is_dir():
            continue

        if "smoke" in run_dir.name:
            continue

        config_path = run_dir / "config.json"
        metrics_path = run_dir / "test_metrics.json"
        history_path = run_dir / "history.json"
        model_path = run_dir / "best_model.pt"

        if not config_path.exists():
            continue

        if not metrics_path.exists():
            continue

        with open(config_path) as f:
            config = json.load(f)

        with open(metrics_path) as f:
            metrics = json.load(f)

        with open(history_path) as f:
            history = json.load(f)

        # Finds best validation epoch
        best = max(
            history,
            key=lambda x: x["macro_f1"]
        )

        # Calculates specificity
        tn, fp = metrics["confusion_matrix"][0]
        fn, tp = metrics["confusion_matrix"][1]

        specificity = tn / (tn + fp)

        # Stores experiment information
        row = {
            "run_name": run_dir.name,
            "model": config["model"],
            "dataset": config["dataset"],
            "status": (
                "interrupted_recovered"
                if run_dir.name == "ast_combined"
                else "completed"
            ),
            "epochs_completed": len(history),
            "best_epoch": best["epoch"],
            "best_val_macro_f1": best["macro_f1"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "specificity": specificity,
            "f1": metrics["f1"],
            "macro_f1": metrics["macro_f1"],
            "auroc": metrics["auroc"],
            "test_loss": metrics["loss"],
            "checkpoint_size_mb": (
                model_path.stat().st_size / 1e6
            ),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        }

        rows.append(row)

    # Saves consolidated results
    df = pd.DataFrame(rows)

    df.to_csv(
        results_dir / "baseline_summary.csv",
        index=False
    )

    print(df.to_string(index=False))

    print("\nSaved results/baseline_summary.csv")


if __name__ == "__main__":
    main()
