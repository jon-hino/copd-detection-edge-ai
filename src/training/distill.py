"""Knowledge distillation training script.

Caches soft logits from a trained teacher run (e.g., `ast_pretrained_combined`)
on its exact `train_split.csv` and trains a smaller student model (`resnet`,
`efficientat`, `lean`, `ssast_tiny`, or `ssast_small`) using a blend of
class-weighted cross-entropy and temperature-scaled KL divergence.

Outputs `config.json`, `*_split.csv`, `history.json`, and `best_model.pt` under
`results/<run_name>/`; run `src/training/evaluate.py --run_name <run_name>` afterward to
compute `test_metrics.json`.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_processing.dataset import RespiratoryDataset, smoke_subset
from models.ast import get_ast
from models.ast_pretrained import get_ast_pretrained
from models.efficientat import get_efficientat
from models.lean import LEAN
from models.resnet import get_resnet18_pretrained
from models.ssast import get_ssast_base, get_ssast_small, get_ssast_tiny
from training.train import evaluate, forward_batch, set_seed

STUDENT_CHOICES = ["resnet", "efficientat", "lean", "ssast_tiny", "ssast_small"]


def build_model(model_name):
    """Instantiates an architecture matching `config['model']`."""
    builders = {
        "resnet": get_resnet18_pretrained,
        "efficientat": get_efficientat,
        "ast": get_ast,
        "ast_pretrained": get_ast_pretrained,
        "lean": LEAN,
        "ssast_tiny": get_ssast_tiny,
        "ssast_small": get_ssast_small,
        "ssast_base": get_ssast_base,
    }
    if model_name not in builders:
        raise ValueError(f"Unknown model: {model_name}")
    return builders[model_name]()


class DistillDataset(Dataset):
    """Wraps `RespiratoryDataset` and appends precomputed teacher logits."""

    def __init__(self, base_ds, teacher_logits):
        if len(base_ds) != len(teacher_logits):
            raise ValueError(
                f"Length mismatch: dataset={len(base_ds)} vs logits={len(teacher_logits)}"
            )
        self.base_ds = base_ds
        self.teacher_logits = teacher_logits

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        # Preserves both 2-tuples (spectrogram models) and 3-tuples (LEAN)
        return (*self.base_ds[idx], self.teacher_logits[idx])


@torch.no_grad()
def cache_teacher_logits(teacher_dir, teacher_cfg, train_df, batch_size, device):
    """Runs the frozen teacher once on `train_df` and returns CPU logits."""
    teacher = build_model(teacher_cfg["model"])
    teacher.load_state_dict(
        torch.load(teacher_dir / "best_model.pt", map_location="cpu", weights_only=True)
    )
    teacher = teacher.to(device).eval()

    t_loader = DataLoader(
        RespiratoryDataset(train_df, teacher_cfg["model"]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    chunks = []
    for batch in t_loader:
        outputs, _ = forward_batch(teacher, batch, device)
        chunks.append(outputs.cpu())

    del teacher
    torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0)


def distill_loss(student_logits, labels, t_logits, criterion, alpha=0.5, temp=3.0):
    """Combines class-weighted CE against labels with KL against teacher logits."""
    ce = criterion(student_logits, labels)
    kd = F.kl_div(
        F.log_softmax(student_logits / temp, dim=1),
        F.softmax(t_logits / temp, dim=1),
        reduction="batchmean",
    ) * (temp ** 2)
    return alpha * ce + (1.0 - alpha) * kd


def train_epoch_distill(model, loader, criterion, optimizer, device, alpha, temp):
    """Trains student for one epoch using hard labels + cached teacher logits."""
    model.train()
    total_loss = 0.0

    for batch in loader:
        *sample_and_label, t_logits = batch
        t_logits = t_logits.to(device)

        optimizer.zero_grad()
        student_logits, labels = forward_batch(model, sample_and_label, device)
        loss = distill_loss(
            student_logits, labels, t_logits, criterion, alpha=alpha, temp=temp
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    return total_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description="Distill a trained teacher into a smaller student.")
    parser.add_argument("--teacher_run", type=str, default="ast_pretrained_combined")
    parser.add_argument("--student", choices=STUDENT_CHOICES, required=True)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight on hard-label CE loss; (1 - alpha) on KL distillation.")
    parser.add_argument("--temp", type=float, default=3.0,
                        help="Softmax temperature for KL distillation.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny one-epoch run to check the pipeline end to end.")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type != "cuda":
        raise RuntimeError("CUDA is unavailable. Check PyTorch installation.")
    print("GPU:", torch.cuda.get_device_name(0))

    teacher_dir = Path("results") / args.teacher_run
    with open(teacher_dir / "config.json") as f:
        teacher_cfg = json.load(f)

    # Reuse the teacher's exact patient-level splits to prevent data leakage
    train_df = pd.read_csv(teacher_dir / "train_split.csv", dtype={"patient_id": str})
    val_df = pd.read_csv(teacher_dir / "val_split.csv", dtype={"patient_id": str})
    test_df = pd.read_csv(teacher_dir / "test_split.csv", dtype={"patient_id": str})

    if args.smoke:
        train_df, val_df, test_df = (smoke_subset(df) for df in (train_df, val_df, test_df))

    run_dir = Path("results") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        df.to_csv(run_dir / f"{name}_split.csv", index=False)
        print(
            name,
            "chunks:", len(df),
            "patients:", df["patient_group"].nunique(),
            "labels:", df["label"].value_counts().to_dict(),
        )
        if set(df["label"]) != {0, 1}:
            raise ValueError(f"{name} split is missing a class")

    print(f"Caching teacher logits from {args.teacher_run} ({teacher_cfg['model']})...")
    teacher_logits = cache_teacher_logits(
        teacher_dir, teacher_cfg, train_df, batch_size=args.batch_size, device=device
    )

    train_dataset = DistillDataset(
        RespiratoryDataset(train_df, args.student), teacher_logits
    )
    val_dataset = RespiratoryDataset(val_df, args.student)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    student = build_model(args.student).to(device)

    counts = np.bincount(train_df["label"].astype(int), minlength=2)
    weights = torch.tensor(
        len(train_df) / (2.0 * counts), dtype=torch.float32, device=device
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)

    print("Student:", args.student)
    print("Class weights:", weights.tolist())
    print("Parameters:", sum(p.numel() for p in student.parameters()))

    # Keep `model` and `dataset` keys compatible with evaluate.py and summarize_results.py
    config_out = {
        **vars(args),
        "model": args.student,
        "dataset": teacher_cfg["dataset"],
        "teacher_model": teacher_cfg["model"],
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(config_out, f, indent=4)

    best_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    for epoch in range(args.epochs):
        train_loss = train_epoch_distill(
            student, train_loader, criterion, optimizer, device,
            alpha=args.alpha, temp=args.temp,
        )
        val_metrics = evaluate(student, val_loader, criterion, device)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}",
            flush=True,
        )

        history.append({"epoch": epoch + 1, "train_loss": train_loss, **val_metrics})
        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=4)

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(student.state_dict(), run_dir / "best_model.pt")
            print("Saved best model", flush=True)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print("Early stopping")
            break

    print(f"\nTraining complete. Run `python src/training/evaluate.py --run_name {args.run_name}` to score the test split.")


if __name__ == "__main__":
    main()