"""Train a transfer-learning ResNet18 classifier for PCG Mel spectrograms."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
import urllib.request
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import onnxruntime
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from cnn_custom import build_dataset, stratified_split_indices, tune_threshold
from features import N_MELS, SR
from mlflow_setup import MLFLOW_TRACKING_URI


LABELS = ("normal", "abnormal")
MLFLOW_EXPERIMENT = "audio-engine-benchmark"
REGISTERED_MODEL_NAME = "cardio-cnn-transfer"
DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "api" / "ourdataset" / "train"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "models" / "cnn_transfer"
DEFAULT_RESULTS = Path(__file__).resolve().parent / "outputs" / "cnn_transfer_results.csv"
RANDOM_STATE = 42
PHASE_ONE_EPOCHS = 5


def build_model() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3)
    model.fc = nn.Linear(512, 2)
    return model


def set_trainable_layers(model: nn.Module, phase: int) -> int:
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    if phase == 2:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def evaluate_phase(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    tracker,
) -> tuple[float, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()
    train_loss = 0.0
    train_samples = 0
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(inputs.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        train_loss += float(loss.item()) * len(labels)
        train_samples += len(labels)

    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    validation_loss = 0.0
    validation_samples = 0
    with torch.no_grad():
        for inputs, labels in validation_loader:
            logits = model(inputs.to(device))
            validation_loss += float(criterion(logits, labels.to(device)).item()) * len(labels)
            validation_samples += len(labels)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    val_accuracy = float(accuracy_score(targets, predictions))
    val_recall = float(recall_score(targets, predictions, pos_label=1, zero_division=0))
    tracker.log_metrics(
        {
            "train_loss": train_loss / train_samples,
            "val_loss": validation_loss / validation_samples,
            "val_accuracy": val_accuracy,
            "val_abnormal_recall": val_recall,
        },
        step=epoch,
    )
    return val_accuracy, val_recall


def validation_probabilities(
    model: nn.Module,
    validation_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities: list[np.ndarray] = []
    targets: list[int] = []
    model.eval()
    with torch.no_grad():
        for inputs, labels in validation_loader:
            probabilities.extend(torch.softmax(model(inputs.to(device)), dim=1).cpu().numpy())
            targets.extend(labels.tolist())
    return np.asarray(probabilities), np.asarray(targets)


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
) -> tuple[nn.Module, dict[str, float], int, float, int]:
    split_generator = torch.Generator().manual_seed(RANDOM_STATE)
    train_idx, val_idx = stratified_split_indices(y, 0.2, split_generator)
    loader_generator = torch.Generator().manual_seed(RANDOM_STATE)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx])),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx])),
        batch_size=batch_size,
    )

    model = build_model().to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_recall = -1.0
    best_epoch = 0
    started = time.perf_counter()
    phase_one_epochs = min(PHASE_ONE_EPOCHS, epochs)
    phases = [(1, phase_one_epochs, learning_rate)]
    if epochs > phase_one_epochs:
        phases.append((2, epochs - phase_one_epochs, 1e-4))

    for phase, phase_epochs, phase_learning_rate in phases:
        trainable_params = set_trainable_layers(model, phase)
        tracker.log_params({f"trainable_params_phase_{phase}": trainable_params})
        optimizer = torch.optim.Adam(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=phase_learning_rate,
        )
        epochs_without_improvement = 0
        for phase_epoch in range(1, phase_epochs + 1):
            epoch = phase_epoch + (phase - 1) * phase_one_epochs
            _, val_recall = evaluate_phase(
                model,
                train_loader,
                validation_loader,
                device,
                optimizer,
                epoch,
                tracker,
            )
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
        raise RuntimeError("Aucun checkpoint CNN transfer valide n'a ete produit.")
    model.load_state_dict(best_state)
    probabilities, targets = validation_probabilities(model, validation_loader, device)
    threshold, metrics = tune_threshold(probabilities, targets)
    predictions = (probabilities[:, 1] >= threshold).astype(np.int64)
    metrics["precision"] = float(precision_score(targets, predictions, pos_label=1, zero_division=0))
    metrics["training_time_seconds"] = time.perf_counter() - started
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "best_model.pt")
    return model, metrics, best_epoch, threshold, int(trainable_params)


def export_and_validate(model: nn.Module, output_dir: Path, fixed_frames: int) -> Path:
    onnx_path = output_dir / "cnn_transfer.onnx"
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
    parser = argparse.ArgumentParser(description="Entrainement CNN transfer learning PCG")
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

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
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
        mlflow_run = mlflow.start_run(run_name="cnn_transfer")

    class Tracker:
        def log_metrics(self, values: dict[str, float], step: int) -> None:
            if not args.no_mlflow:
                mlflow.log_metrics(values, step=step)

        def log_params(self, values: dict[str, int]) -> None:
            if not args.no_mlflow:
                mlflow.log_params(values)

    try:
        tracker = Tracker()
        if not args.no_mlflow:
            mlflow.log_params(
                {
                    "model_family": "cnn_transfer",
                    "sample_rate": SR,
                    "n_mels": N_MELS,
                    "fixed_frames": fixed_frames,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "patience": args.patience,
                    "device": str(device),
                    "phase_one_epochs": min(PHASE_ONE_EPOCHS, args.epochs),
                    "phase_two_learning_rate": 1e-4,
                }
            )
        model, metrics, best_epoch, threshold, trainable_params = train_model(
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
        if not args.no_mlflow:
            mlflow.log_params(
                {
                    "threshold": threshold,
                    "best_trainable_params": trainable_params,
                }
            )
        onnx_path = export_and_validate(model, args.output, fixed_frames)
        metadata_path = args.output / "metadata.json"
        metadata_path.write_text(
            json.dumps(
                {
                    "model_name": "cnn_transfer",
                    "feature_type": "mel_spectrogram_2d",
                    "sample_rate": SR,
                    "n_mels": N_MELS,
                    "fixed_frames": fixed_frames,
                    "classes": list(LABELS),
                    "best_epoch": best_epoch,
                    "threshold": threshold,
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
            f"precision={metrics['precision']:.4f} "
            f"f1_score={metrics['f1_score']:.4f} "
            f"training_time_seconds={metrics['training_time_seconds']:.2f}"
        )
    finally:
        if not args.no_mlflow and mlflow_run is not None:
            mlflow.end_run()


if __name__ == "__main__":
    main()
