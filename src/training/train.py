import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_processing.dataset import (
    RespiratoryDataset,
    load_metadata,
    split_metadata,
    split_leave_one_dataset_out,
    load_saved_splits,
    smoke_subset,
    HOLDOUT_DATASETS
)
from models.resnet import get_resnet18_pretrained
from models.efficientat import get_efficientat
from models.ast import get_ast
from models.lean import LEAN
from models.ast_pretrained import get_ast_pretrained
from models.ssast import get_ssast_tiny, get_ssast_small, get_ssast_base

# Sets random seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Handles different model input and output formats
def forward_batch(model, batch, device):

    if len(batch) == 3:
        wave, mel, labels = batch

        wave = wave.to(device)
        mel = mel.to(device)
        labels = labels.to(device)

        outputs = model(wave, mel)

    else:
        inputs, labels = batch

        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)

    # AST returns an output object containing logits
    if hasattr(outputs, "logits"):
        outputs = outputs.logits

    return outputs, labels


# Trains model for one epoch
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    for batch in loader:
        optimizer.zero_grad()

        outputs, labels = forward_batch(model, batch, device)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    return total_loss / len(loader.dataset)


# Evaluates model
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for batch in loader:
            outputs, labels = forward_batch(model, batch, device)
            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_probabilities.extend(probabilities[:, 1].cpu().tolist())

    auc = None

    if len(set(all_labels)) == 2:
        auc = float(roc_auc_score(all_labels, all_probabilities))

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, all_predictions),
        "precision": precision_score(
            all_labels, all_predictions, zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions, zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions, zero_division=0
        ),
        "macro_f1": f1_score(
            all_labels, all_predictions,
            average="macro", labels=[0, 1], zero_division=0
        ),
        "auroc": auc,
        "confusion_matrix": confusion_matrix(
            all_labels, all_predictions, labels=[0, 1]
        ).tolist()
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["resnet", "efficientat", "ast", "lean", "ast_pretrained", "ssast_tiny", "ssast_small", "ssast_base"],
        default="resnet"
    )

    parser.add_argument(
        "--dataset",
        choices=["icbhi", "combined"],
        default="icbhi"
    )

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--run_name", type=str, required=True)

    # Reuses another run's saved splits; --seed then only changes training
    parser.add_argument("--split_from", type=str, default=None)

    # Tests on one whole dataset and trains on the other two
    parser.add_argument(
        "--holdout_dataset",
        choices=list(HOLDOUT_DATASETS),
        default=None
    )

    # Tiny one-epoch run to check the pipeline end to end
    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    if args.split_from and args.holdout_dataset:
        parser.error("--split_from and --holdout_dataset cannot be combined")

    if args.holdout_dataset and args.dataset != "combined":
        parser.error("--holdout_dataset needs --dataset combined")

    if args.smoke:
        args.epochs = 1

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    if device.type != "cuda":
        raise RuntimeError("CUDA is unavailable. Check PyTorch installation.")

    print("GPU:", torch.cuda.get_device_name(0))

    # Selects datasets
    data_dirs = ["data/ICBHIprocessed"]

    if args.dataset == "combined":
        data_dirs += [
            "data/KAUHprocessed",
            "data/SPRSoundprocessed"
        ]

    metadata = load_metadata(data_dirs)

    if args.split_from:
        train_df, val_df, test_df = load_saved_splits(
            Path("results") / args.split_from
        )

    elif args.holdout_dataset:
        train_df, val_df, test_df = split_leave_one_dataset_out(
            metadata, args.holdout_dataset, seed=args.seed
        )

    else:
        train_df, val_df, test_df = split_metadata(
            metadata, seed=args.seed
        )

    if args.smoke:
        train_df = smoke_subset(train_df)
        val_df = smoke_subset(val_df)
        test_df = smoke_subset(test_df)

    # Creates separate directory for each experiment
    run_dir = Path("results") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    # Saves patient-level splits
    for name, df in [
        ("train", train_df),
        ("val", val_df),
        ("test", test_df)
    ]:
        df.to_csv(run_dir / f"{name}_split.csv", index=False)

        print(
            name,
            "chunks:", len(df),
            "patients:", df["patient_group"].nunique(),
            "labels:", df["label"].value_counts().to_dict()
        )

        if set(df["label"]) != {0, 1}:
            raise ValueError(f"{name} split is missing a class")

    # Creates datasets
    train_dataset = RespiratoryDataset(train_df, args.model)
    val_dataset = RespiratoryDataset(val_df, args.model)
    test_dataset = RespiratoryDataset(test_df, args.model)

    # Creates dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # Initializes model
    if args.model == "resnet":
        model = get_resnet18_pretrained()

    elif args.model == "efficientat":
        model = get_efficientat()

    elif args.model == "ast":
        model = get_ast()

    elif args.model == "lean":
        model = LEAN()

    elif args.model == "ast_pretrained":
        model = get_ast_pretrained()

    elif args.model == "ssast_tiny":
        model = get_ssast_tiny()    

    elif args.model == "ssast_small":
        model = get_ssast_small()

    elif args.model == "ssast_base":
        model = get_ssast_base()

    model = model.to(device)

    # Calculates class weights using training data only
    counts = np.bincount(
        train_df["label"].astype(int),
        minlength=2
    )

    weights = len(train_df) / (2.0 * counts)

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr
    )

    print("Class weights:", weights.tolist())
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=4)

    best_f1 = -1.0
    epochs_without_improvement = 0
    history = []

    # Training loop
    for epoch in range(args.epochs):

        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_metrics = evaluate(
            model, val_loader, criterion, device
        )

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}",
            flush=True
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **val_metrics
        })

        with open(run_dir / "history.json", "w") as f:
            json.dump(history, f, indent=4)

        # Saves best model based on validation macro-F1
        if val_metrics["macro_f1"] > best_f1:

            best_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                run_dir / "best_model.pt"
            )

            print("Saved best model", flush=True)

        else:
            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= args.patience:
            print("Early stopping")
            break

    # Loads best model
    model.load_state_dict(
        torch.load(
            run_dir / "best_model.pt",
            map_location=device,
            weights_only=True
        )
    )

    # Final evaluation
    test_metrics = evaluate(
        model, test_loader, criterion, device
    )

    print("\nTest results:")
    print(json.dumps(test_metrics, indent=4))

    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=4)


if __name__ == "__main__":
    main()

