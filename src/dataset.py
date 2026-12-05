from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import GroupShuffleSplit


# Loads processed respiratory sound datasets
def load_metadata(data_dirs):
    frames = []

    for data_dir in data_dirs:
        data_dir = Path(data_dir)
        df = pd.read_csv(
            data_dir / "metadata.csv",
            dtype={"patient_id": str}
        )

        df["data_dir"] = str(data_dir)
        df["dataset_name"] = data_dir.name

        # Prevents patient ID collisions across datasets
        df["patient_group"] = (
            df["dataset_name"] + "_" + df["patient_id"]
        )

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# Splits data by patient rather than individual chunks
def split_metadata(df, seed=42):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=seed
    )

    train_idx, remaining_idx = next(
        splitter.split(df, groups=df["patient_group"])
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    remaining_df = df.iloc[remaining_idx].reset_index(drop=True)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=seed
    )

    val_idx, test_idx = next(
        splitter.split(
            remaining_df,
            groups=remaining_df["patient_group"]
        )
    )

    val_df = remaining_df.iloc[val_idx].reset_index(drop=True)
    test_df = remaining_df.iloc[test_idx].reset_index(drop=True)

    # Checks for patient overlap
    train_patients = set(train_df["patient_group"])
    val_patients = set(val_df["patient_group"])
    test_patients = set(test_df["patient_group"])

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    return train_df, val_df, test_df


# Maps --holdout_dataset names to processed dataset folders
HOLDOUT_DATASETS = {
    "icbhi": "ICBHIprocessed",
    "kauh": "KAUHprocessed",
    "sprsound": "SPRSoundprocessed"
}


# Holds out one whole dataset for testing; splits the rest by patient
def split_leave_one_dataset_out(df, holdout, seed=42, val_size=0.15):
    is_test = df["dataset_name"] == HOLDOUT_DATASETS[holdout]

    test_df = df[is_test].reset_index(drop=True)
    remaining_df = df[~is_test].reset_index(drop=True)

    if len(test_df) == 0 or len(remaining_df) == 0:
        raise ValueError(
            f"Holding out {holdout} needs the combined dataset"
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=val_size,
        random_state=seed
    )

    train_idx, val_idx = next(
        splitter.split(
            remaining_df,
            groups=remaining_df["patient_group"]
        )
    )

    train_df = remaining_df.iloc[train_idx].reset_index(drop=True)
    val_df = remaining_df.iloc[val_idx].reset_index(drop=True)

    # Checks for patient overlap
    train_patients = set(train_df["patient_group"])
    val_patients = set(val_df["patient_group"])
    test_patients = set(test_df["patient_group"])

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    return train_df, val_df, test_df


# Loads the saved patient-level splits of an earlier run
def load_saved_splits(run_dir):
    run_dir = Path(run_dir)

    return tuple(
        pd.read_csv(
            run_dir / f"{name}_split.csv",
            dtype={"patient_id": str}
        )
        for name in ("train", "val", "test")
    )


# Keeps a few chunks per class and dataset for quick end-to-end tests
def smoke_subset(df, per_group=24):
    return (
        df.groupby(["dataset_name", "label"])
        .head(per_group)
        .reset_index(drop=True)
    )


class RespiratoryDataset(Dataset):

    def __init__(self, metadata, model_name="resnet"):
        self.metadata = metadata.reset_index(drop=True)
        self.model_name = model_name

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]

        data_dir = Path(row["data_dir"])
        chunk_name = row["chunk_name"]

        # Loads mel spectrogram
        mel_path = data_dir / "2d_mels" / (chunk_name + ".npy")
        mel = np.load(mel_path).astype(np.float32)

        if mel.shape != (128, 157):
            raise ValueError(f"Unexpected mel shape: {mel_path}: {mel.shape}")

        # Normalizes dB values to 0-1
        mel = np.clip((mel + 80.0) / 80.0, 0.0, 1.0)
        mel = torch.from_numpy(mel)

        label = torch.tensor(int(row["label"]), dtype=torch.long)

        # LEAN uses both waveform and spectrogram
        if self.model_name == "lean":
            wav_path = data_dir / "1d_wavs" / (chunk_name + ".wav")
            wave, sr = sf.read(wav_path, dtype="float32")

            if sr != 16000 or wave.shape != (80000,):
                raise ValueError(f"Unexpected waveform: {wav_path}")

            wave = torch.from_numpy(wave)

            return wave, mel, label

        # AST expects time x frequency
        if self.model_name in ("ast", "ast_pretrained", "ssast_tiny", "ssast_small", "ssast_base"):
            return mel.transpose(0, 1), label

        # ResNet and MobileNet expect channel x frequency x time
        return mel.unsqueeze(0), label
