import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_processing.dataset import RespiratoryDataset
from training.train import evaluate

from models.resnet import get_resnet18_pretrained
from models.efficientat import get_efficientat
from models.ast import get_ast
from models.lean import LEAN
from models.ast_pretrained import get_ast_pretrained
from models.ssast import get_ssast_tiny, get_ssast_small, get_ssast_base


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", required=True)
    args = parser.parse_args()

    run_dir = Path("results") / args.run_name

    # Loads original experiment configuration
    with open(run_dir / "config.json") as f:
        config = json.load(f)

    model_name = config["model"]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Model:", model_name)

    # Loads original patient-level splits
    train_df = pd.read_csv(
        run_dir / "train_split.csv",
        dtype={"patient_id": str}
    )

    test_df = pd.read_csv(
        run_dir / "test_split.csv",
        dtype={"patient_id": str}
    )

    print("Test chunks:", len(test_df))
    print("Test patients:", test_df["patient_group"].nunique())

    # Initializes model architecture
    if model_name == "resnet":
        model = get_resnet18_pretrained()

    elif model_name == "efficientat":
        model = get_efficientat()

    elif model_name == "ast":
        model = get_ast()

    elif model_name == "lean":
        model = LEAN()

    elif model_name == "ast_pretrained":
        model = get_ast_pretrained()
        
    elif model_name == "ssast_tiny":
        model = get_ssast_tiny()    

    elif model_name == "ssast_small":
        model = get_ssast_small()

    elif model_name == "ssast_base":
        model = get_ssast_base()

    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Loads saved model weights
    model.load_state_dict(
        torch.load(
            run_dir / "best_model.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    # Recreates original class weights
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

    # Creates test dataloader
    test_dataset = RespiratoryDataset(
        test_df,
        model_name
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    # Evaluates saved checkpoint
    metrics = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print("\nTest results:")
    print(json.dumps(metrics, indent=4))

    # Saves evaluation results without overwriting originals
    output_path = run_dir / "test_metrics.json"

    if output_path.exists():
        output_path = run_dir / "reevaluated_test_metrics.json"

    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
