"""Train a custom 2D CNN classifier for PCG Mel spectrograms."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time
import urllib.request
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import onnxruntime
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from features import N_MELS, SR, compute_fixed_frames, extract_mel_feature
from mlflow_setup import MLFLOW_TRACKING_URI


LABELS = ("normal", "abnormal")
MLFLOW_EXPERIMENT = "audio-engine-benchmark"
REGISTERED_MODEL_NAME = "cardio-cnn-custom"
DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "api" / "ourdataset" / "train"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "models" / "cnn"
DEFAULT_RESULTS = Path(__file__).resolve().parent / "outputs" / "cnn_results.csv"
RANDOM_STATE = 42


class CustomCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def collect_files(dataset_dir: Path) -> tuple[list[Path], np.ndarray]:
    files: list[Path] = []
    labels: list[int] = []
    for label_index, label in enumerate(LABELS):
        label_files = sorted((dataset_dir / label).glob("*.wav"))
        files.extend(label_files)
        labels.extend([label_index] * len(label_files))
    if not files or len(set(labels)) != len(LABELS):
        raise ValueError("Le dataset doit contenir des fichiers dans normal et abnormal.")
    return files, np.asarray(labels, dtype=np.int64)


def build_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    files, labels = collect_files(dataset_dir)
    fixed_frames = compute_fixed_frames(files)
    features: list[np.ndarray] = []
    valid_labels: list[int] = []
    for file_path, label in zip(files, labels):
        try:
            feature, _ = extract_mel_feature(file_path, fixed_frames)
        except Exception as exc:
            print(f"Fichier ignore {file_path}: {exc}")
            continue
        features.append(feature.reshape(1, N_MELS, fixed_frames))
        valid_labels.append(int(label))
    if not features or len(set(valid_labels)) != len(LABELS):
        raise ValueError("Aucun dataset CNN valide avec les deux classes.")
    return np.asarray(features, dtype=np.float32), np.asarray(valid_labels, dtype=np.int64), fixed_frames


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs.to(device))
            total_loss += float(criterion(logits, labels.to(device)).item()) * len(labels)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    return (
        total_loss / len(targets),
        float(accuracy_score(targets, predictions)),
        float(recall_score(targets, predictions, pos_label=1, zero_division=0)),
    )


def train_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    output_dir: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    device: torch.device,
    tracker,
) -> tuple[CustomCNN, dict[str, float], int]:
    train_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx])),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx])),
        batch_size=batch_size,
    )

    model = CustomCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_recall = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(labels)

        val_loss, val_accuracy, val_recall = evaluate(model, val_loader, device)
        epoch_metrics = {
            "train_loss": train_loss / len(train_idx),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_abnormal_recall": val_recall,
        }
        tracker.log_metrics(epoch_metrics, step=epoch)
        if val_recall > best_recall:
            best_recall = val_recall
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("Aucun checkpoint CNN valide n'a ete produit.")
    model.load_state_dict(best_state)
    duration = time.perf_counter() - started
    _, val_accuracy, val_recall = evaluate(model, val_loader, device)
    logits = []
    targets = []
    model.eval()
    with torch.no_grad():
        for inputs, labels in val_loader:
            logits.extend(model(inputs.to(device)).argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    metrics = {
        "accuracy": float(accuracy_score(targets, logits)),
        "abnormal_recall": val_recall,
        "f1_score": float(f1_score(targets, logits, pos_label=1, zero_division=0)),
        "training_time_seconds": duration,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "best_model.pt")
    return model, metrics, best_epoch


def export_and_validate(model: CustomCNN, output_dir: Path, fixed_frames: int) -> Path:
    onnx_path = output_dir / "cnn_custom.onnx"
    model_cpu = model.to("cpu").eval()
    dummy_input = torch.zeros(1, 1, N_MELS, fixed_frames, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy_input,
        onnx_path,
        input_names=["mel_spectrogram"],
        output_names=["logits"],
        dynamic_axes=None,
        opset_version=17,
    )
    onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrainement CNN 2D custom PCG")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size et patience doivent etre positifs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, fixed_frames = build_dataset(args.dataset)
    mlflow_run = None
    if not args.no_mlflow:
        try:
            urllib.request.urlopen(f"{MLFLOW_TRACKING_URI}/health", timeout=5)
        except Exception as exc:
            raise SystemExit(f"MLflow injoignable sur {MLFLOW_TRACKING_URI}: {exc}")
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        mlflow_run = mlflow.start_run(run_name="cnn_custom")

    class Tracker:
        def log_metrics(self, values: dict[str, float], step: int) -> None:
            if not args.no_mlflow:
                mlflow.log_metrics(values, step=step)

    try:
        tracker = Tracker()
        if not args.no_mlflow:
            mlflow.log_params(
                {
                    "model_family": "cnn_custom",
                    "sample_rate": SR,
                    "n_mels": N_MELS,
                    "fixed_frames": fixed_frames,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "patience": args.patience,
                    "device": str(device),
                }
            )
        model, metrics, best_epoch = train_model(
            X,
            y,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
            device=device,
            tracker=tracker,
        )
        onnx_path = export_and_validate(model, args.output, fixed_frames)
        metadata_path = args.output / "metadata.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "model_name": "cnn_custom",
                    "feature_type": "mel_spectrogram_2d",
                    "sample_rate": SR,
                    "n_mels": N_MELS,
                    "fixed_frames": fixed_frames,
                    "classes": list(LABELS),
                    "best_epoch": best_epoch,
                    "metrics": metrics,
                },
                indent=2,
            )
        )
        args.results.parent.mkdir(parents=True, exist_ok=True)
        with args.results.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metrics))
            writer.writeheader()
            writer.writerow(metrics)
        if not args.no_mlflow:
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(args.output / "best_model.pt"))
            mlflow.log_artifact(str(onnx_path))
            mlflow.log_artifact(str(metadata_path))
            mlflow.pytorch.log_model(
                model.cpu(),
                artifact_path="model",
                registered_model_name=REGISTERED_MODEL_NAME,
            )
        print(
            f"accuracy={metrics['accuracy']:.4f} "
            f"abnormal_recall={metrics['abnormal_recall']:.4f} "
            f"f1_score={metrics['f1_score']:.4f} "
            f"training_time_seconds={metrics['training_time_seconds']:.2f}"
        )
    finally:
        if not args.no_mlflow and mlflow_run is not None:
            mlflow.end_run()


if __name__ == "__main__":
    main()
