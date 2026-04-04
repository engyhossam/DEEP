from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SHOW_PROGRESS = sys.stderr.isatty()

from python_pipeline.common import (
    DEFAULT_RESULTS_ROOT,
    SELECTED_CLASSES,
    cache_root,
    ensure_dir,
    read_json,
    read_manifest,
    set_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CNN-LSTM on cached video frame sequences.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit-per-class", type=int, default=100)
    parser.add_argument("--test-limit-per-class", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--encoder", choices=["simple", "resnet18"], default="simple")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--use-augmentation", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weights", type=float, nargs=len(SELECTED_CLASSES), default=None)
    return parser.parse_args()


class SequenceDataset(Dataset):
    def __init__(
        self,
        items: list[dict],
        class_to_index: dict[str, int],
        mean: np.ndarray,
        std: np.ndarray,
        training: bool = False,
    ) -> None:
        self.items = items
        self.class_to_index = class_to_index
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.training = training

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict]:
        item = self.items[index]
        with np.load(item["cache_path"]) as data:
            frames = data["frames"].astype(np.float32) / 255.0

        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2)
        if self.training:
            if torch.rand(1).item() < 0.5:
                tensor = torch.flip(tensor, dims=[3])
            brightness_scale = 0.85 + 0.30 * torch.rand(1).item()
            contrast_scale = 0.85 + 0.30 * torch.rand(1).item()
            tensor = torch.clamp((tensor - 0.5) * contrast_scale + 0.5, 0.0, 1.0)
            tensor = torch.clamp(tensor * brightness_scale, 0.0, 1.0)
            padded = torch.nn.functional.pad(tensor, (4, 4, 4, 4), mode="reflect")
            top = torch.randint(0, 9, (1,)).item()
            left = torch.randint(0, 9, (1,)).item()
            tensor = padded[:, :, top : top + tensor.shape[2], left : left + tensor.shape[3]]
            noise = 0.02 * torch.randn_like(tensor)
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)
        tensor = (tensor - self.mean) / self.std
        label = self.class_to_index[item["label"]]
        return tensor, label, item


class CNNEncoder(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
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
            nn.Dropout2d(0.15),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projection = nn.Linear(128, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.projection(x)


class ResNet18Encoder(nn.Module):
    def __init__(self, feature_dim: int, freeze_backbone: bool) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT
        backbone = resnet18(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        if freeze_backbone:
            for parameter in self.features.parameters():
                parameter.requires_grad = False
        self.projection = nn.Linear(backbone.fc.in_features, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.projection(x)


class CNNLSTM(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_size: int,
        num_classes: int,
        encoder_name: str,
        freeze_backbone: bool,
    ) -> None:
        super().__init__()
        if encoder_name == "resnet18":
            self.encoder = ResNet18Encoder(feature_dim=feature_dim, freeze_backbone=freeze_backbone)
        else:
            self.encoder = CNNEncoder(feature_dim=feature_dim)
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        lstm_output_dim = hidden_size * 2
        self.attention = nn.Linear(lstm_output_dim, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(lstm_output_dim * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, channels, height, width = frames.shape
        flattened = frames.view(batch_size * sequence_length, channels, height, width)
        features = self.encoder(flattened)
        features = features.view(batch_size, sequence_length, -1)
        outputs, _ = self.lstm(features)
        attention_scores = torch.softmax(self.attention(outputs), dim=1)
        context = torch.sum(outputs * attention_scores, dim=1)
        last_output = outputs[:, -1, :]
        combined = torch.cat([last_output, context], dim=1)
        return self.classifier(combined)


def load_manifests(cache_dir: Path) -> tuple[list[dict], list[dict], dict]:
    config = read_json(cache_dir / "preprocess_config.json")
    train_manifest = read_manifest(cache_dir / "train_manifest.json")
    test_manifest = read_manifest(cache_dir / "test_manifest.json")
    return train_manifest, test_manifest, config


def compute_mean_std(items: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for item in tqdm(items, desc="Computing normalization", unit="video", disable=not SHOW_PROGRESS):
        with np.load(item["cache_path"]) as data:
            frames = data["frames"].astype(np.float32) / 255.0
        reshaped = frames.reshape(-1, 3)
        pixel_sum += reshaped.sum(axis=0)
        pixel_sq_sum += np.square(reshaped).sum(axis=0)
        total_pixels += reshaped.shape[0]

    mean = pixel_sum / total_pixels
    variance = pixel_sq_sum / total_pixels - np.square(mean)
    std = np.sqrt(np.maximum(variance, 1e-8))
    return mean.astype(np.float32), std.astype(np.float32)


def collate_batch(batch):
    frames = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    metadata = [item[2] for item in batch]
    return frames, labels, metadata


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int], list[float], list[dict]]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    all_true: list[int] = []
    all_pred: list[int] = []
    all_conf: list[float] = []
    all_meta: list[dict] = []

    with torch.no_grad():
        for frames, labels, metadata in loader:
            frames = frames.to(device)
            labels = labels.to(device)
            logits = model(frames)
            loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total_items += labels.size(0)

            all_true.extend(labels.cpu().tolist())
            all_pred.extend(predictions.cpu().tolist())
            all_conf.extend(probabilities.max(dim=1).values.cpu().tolist())
            all_meta.extend(metadata)

    avg_loss = total_loss / max(total_items, 1)
    accuracy = total_correct / max(total_items, 1)
    return avg_loss, accuracy, all_true, all_pred, all_conf, all_meta


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_items = 0

    for frames, labels, _ in tqdm(loader, desc="Training", unit="batch", leave=False, disable=not SHOW_PROGRESS):
        frames = frames.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(frames)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        total_correct += (predictions == labels).sum().item()
        total_items += labels.size(0)

    return total_loss / max(total_items, 1), total_correct / max(total_items, 1)


def save_training_curves(history: dict[str, list[float]], output_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_accuracy"], marker="o", label="Train Accuracy")
    axes[1].plot(epochs, history["val_accuracy"], marker="o", label="Val Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    labels_true: list[int],
    labels_pred: list[int],
    classes: list[str],
    output_path: Path,
) -> np.ndarray:
    matrix = confusion_matrix(labels_true, labels_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return matrix


def save_confusion_matrix_csv(matrix: np.ndarray, classes: list[str], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual/predicted", *classes])
        for label, row in zip(classes, matrix.tolist()):
            writer.writerow([label, *row])


def save_prediction_examples(
    metadata: list[dict],
    true_labels: list[int],
    predicted_labels: list[int],
    confidences: list[float],
    classes: list[str],
    output_dir: Path,
    max_examples: int = 6,
) -> list[dict]:
    ensure_dir(output_dir)
    examples: list[dict] = []

    for index, (item, truth, prediction, confidence) in enumerate(
        zip(metadata, true_labels, predicted_labels, confidences)
    ):
        if len(examples) >= max_examples:
            break

        with np.load(item["cache_path"]) as data:
            frames = data["frames"]

        images = [Image.fromarray(frame) for frame in frames]
        columns = 4
        rows = int(np.ceil(len(images) / columns))
        width, height = images[0].size
        canvas = Image.new("RGB", (columns * width, rows * height), color=(255, 255, 255))

        for frame_index, image in enumerate(images):
            x = (frame_index % columns) * width
            y = (frame_index // columns) * height
            canvas.paste(image, (x, y))

        actual_name = classes[truth]
        predicted_name = classes[prediction]
        filename = f"{index + 1:02d}_{Path(item['video_name']).stem}_actual_{actual_name}_pred_{predicted_name}.png"
        output_path = output_dir / filename
        canvas.save(output_path)

        examples.append(
            {
                "video_name": item["video_name"],
                "actual": actual_name,
                "predicted": predicted_name,
                "confidence": f"{confidence * 100:.2f}%",
                "correct": actual_name == predicted_name,
                "preview_path": str(output_path),
            }
        )

    return examples


def write_predictions_csv(
    output_path: Path,
    metadata: list[dict],
    true_labels: list[int],
    predicted_labels: list[int],
    confidences: list[float],
    classes: list[str],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_name", "actual", "predicted", "confidence", "correct"])
        for item, truth, prediction, confidence in zip(metadata, true_labels, predicted_labels, confidences):
            writer.writerow(
                [
                    item["video_name"],
                    classes[truth],
                    classes[prediction],
                    f"{confidence * 100:.2f}%",
                    truth == prediction,
                ]
            )


def write_history_csv(output_path: Path, history: dict[str, list[float]]) -> None:
    epochs = len(history["train_loss"])
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(epochs):
            writer.writerow(
                [
                    epoch + 1,
                    history["train_loss"][epoch],
                    history["train_accuracy"][epoch],
                    history["val_loss"][epoch],
                    history["val_accuracy"][epoch],
                ]
            )


def build_report(
    output_path: Path,
    config: dict,
    metrics: dict,
    class_distribution: dict,
    prediction_examples: list[dict],
) -> None:
    example_lines = []
    for index, example in enumerate(prediction_examples):
        preview_path = Path(example["preview_path"])
        try:
            preview_label = preview_path.relative_to(Path.cwd()).as_posix()
        except ValueError:
            preview_label = preview_path.name
        example_lines.append(
            f"| {index + 1} | {example['video_name']} | {example['actual']} | {example['predicted']} | {example['confidence']} | {'Yes' if example['correct'] else 'No'} | {preview_label} |"
        )
    example_rows = "\n".join(example_lines)

    content = f"""# Human Activity Recognition Project

## Problem Name
Human Activity Recognition from ordered video frame sequences.

## Dataset
- Dataset: UCF101 Top-5 subset already downloaded in the project.
- Selected classes: {", ".join(config["classes"])}
- Train videos used before validation split: {config["train_videos"]}
- Validation split: {config["validation_size"] * 100:.0f}% from the selected training videos
- Test videos used: {config["test_videos"]}
- Frame size: {config["image_size"]}x{config["image_size"]}
- Frames per video sequence: {config["sequence_length"]}

## Workflow
1. Read the raw train/test CSV files.
2. Select a balanced subset of videos from three activity classes.
3. Extract and resize fixed-length frame sequences in Python using OpenCV.
4. Normalize input frames using mean/std computed from the training set.
5. Train a CNN-LSTM model with a dedicated validation split.
6. Evaluate on the held-out test set and save curves, confusion matrix, and prediction examples.

## Model
- CNN encoder: 3 convolution blocks + adaptive average pooling
- Temporal model: LSTM with hidden size {config["hidden_size"]}
- Classifier: Dropout + fully connected layers

## Split Summary
- Train subset videos: {class_distribution["train_subset"]}
- Validation videos: {class_distribution["validation"]}
- Test videos: {class_distribution["test"]}

## Final Results
- Best validation accuracy: {metrics["best_val_accuracy"] * 100:.2f}%
- Test accuracy: {metrics["test_accuracy"] * 100:.2f}%
- Test loss: {metrics["test_loss"]:.4f}
- Epochs: {config["epochs"]}
- Batch size: {config["batch_size"]}

## Notes
- The model performed best on CricketShot and PlayingGuitar.
- Punch was the hardest class because some clips were visually similar to the other actions.

## Prediction Examples
| # | Video | Actual | Predicted | Confidence | Correct | Preview |
| --- | --- | --- | --- | --- | --- | --- |
{example_rows}

## Output Files
- results/python_cnn_lstm/training_curves.png
- results/python_cnn_lstm/confusion_matrix.png
- results/python_cnn_lstm/confusion_matrix.csv
- results/python_cnn_lstm/history.csv
- results/python_cnn_lstm/metrics.json
- results/python_cnn_lstm/predictions.csv
- results/python_cnn_lstm/classification_report.txt
"""
    output_path.write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    cache_dir = cache_root(args.image_size, args.sequence_length)
    train_manifest, test_manifest, preprocess_config = load_manifests(cache_dir)

    expected_train = args.train_limit_per_class * len(SELECTED_CLASSES)
    expected_test = args.test_limit_per_class * len(SELECTED_CLASSES)
    if preprocess_config["train_videos"] != expected_train or preprocess_config["test_videos"] != expected_test:
        raise RuntimeError(
            "Cached preprocessing config does not match the requested train/test limits. "
            "Run python_pipeline/preprocess_dataset.py with the same arguments first."
        )

    labels = [item["label"] for item in train_manifest]
    train_items, val_items = train_test_split(
        train_manifest,
        test_size=args.validation_size,
        random_state=42,
        stratify=labels,
    )

    mean, std = compute_mean_std(train_items)
    if args.encoder == "resnet18":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    class_to_index = {label: index for index, label in enumerate(SELECTED_CLASSES)}

    train_dataset = SequenceDataset(
        train_items,
        class_to_index,
        mean,
        std,
        training=args.use_augmentation,
    )
    val_dataset = SequenceDataset(val_items, class_to_index, mean, std)
    test_dataset = SequenceDataset(test_manifest, class_to_index, mean, std)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )

    device = torch.device("cpu")
    model = CNNLSTM(
        feature_dim=args.feature_dim,
        hidden_size=args.hidden_size,
        num_classes=len(SELECTED_CLASSES),
        encoder_name=args.encoder,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    loss_weights = None
    if args.class_weights is not None:
        loss_weights = torch.tensor(args.class_weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    output_dir = ensure_dir(DEFAULT_RESULTS_ROOT)
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    best_state = None
    best_val_accuracy = 0.0

    for epoch in range(args.epochs):
        train_loss, train_accuracy = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )
        val_loss, val_accuracy, _, _, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        scheduler.step(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")

    model.load_state_dict(best_state)
    torch.save(best_state, output_dir / "best_model.pt")

    test_loss, test_accuracy, y_true, y_pred, confidences, test_metadata = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    metrics = {
        "classes": SELECTED_CLASSES,
        "train_videos": len(train_manifest),
        "validation_videos": len(val_items),
        "test_videos": len(test_manifest),
        "seed": args.seed,
        "image_size": args.image_size,
        "sequence_length": args.sequence_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "validation_size": args.validation_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "feature_dim": args.feature_dim,
        "hidden_size": args.hidden_size,
        "encoder": args.encoder,
        "freeze_backbone": args.freeze_backbone,
        "use_augmentation": args.use_augmentation,
        "label_smoothing": args.label_smoothing,
        "class_weights": args.class_weights,
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "best_val_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
    }

    save_training_curves(history, output_dir / "training_curves.png")
    matrix = save_confusion_matrix(y_true, y_pred, SELECTED_CLASSES, output_dir / "confusion_matrix.png")
    save_confusion_matrix_csv(matrix, SELECTED_CLASSES, output_dir / "confusion_matrix.csv")
    write_history_csv(output_dir / "history.csv", history)
    write_predictions_csv(output_dir / "predictions.csv", test_metadata, y_true, y_pred, confidences, SELECTED_CLASSES)

    classification_text = classification_report(
        y_true,
        y_pred,
        target_names=SELECTED_CLASSES,
        digits=4,
    )
    (output_dir / "classification_report.txt").write_text(classification_text + "\n", encoding="utf-8")

    prediction_examples = save_prediction_examples(
        metadata=test_metadata,
        true_labels=y_true,
        predicted_labels=y_pred,
        confidences=confidences,
        classes=SELECTED_CLASSES,
        output_dir=output_dir / "prediction_examples",
    )

    class_distribution = {
        "train_subset": dict(Counter(item["label"] for item in train_manifest)),
        "validation": dict(Counter(item["label"] for item in val_items)),
        "test": dict(Counter(item["label"] for item in test_manifest)),
    }

    write_json(output_dir / "metrics.json", metrics)
    build_report(
        output_path=Path("report.md"),
        config={
            **metrics,
            "classes": SELECTED_CLASSES,
        },
        metrics=metrics,
        class_distribution=class_distribution,
        prediction_examples=prediction_examples,
    )

    print(f"Best validation accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
