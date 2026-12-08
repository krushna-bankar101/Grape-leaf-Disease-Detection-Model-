
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch_directml

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from torchvision.models import (
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights,
)

from grapeguard_dataset import (
    CLASS_NAMES,
    create_dataloaders,
)


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch_directml.device(0)

BATCH_SIZE = 4
HEAD_EPOCHS = 5
FINETUNE_EPOCHS = 10

HEAD_LR = 0.001
FINETUNE_LR = 0.0001

NUM_CLASSES = len(CLASS_NAMES)
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

print("=" * 55)
print("GRAPEGUARD - MOBILENETV3 TRAINING")
print("=" * 55)

print("Device:", torch_directml.device_name(0))
print("Architecture: MobileNetV3-Large")
print("Classes:", NUM_CLASSES)
print("Batch size:", BATCH_SIZE)


# ==================================================
# DATA LOADERS
# ==================================================

train_loader, val_loader, test_loader = (
    create_dataloaders(batch_size=BATCH_SIZE)
)

print("\nDataset sizes:")
print("Training:", len(train_loader.dataset))
print("Validation:", len(val_loader.dataset))
print("Test:", len(test_loader.dataset))


# ==================================================
# CLASS WEIGHTS
# ==================================================

# Inverse-frequency class weights calculated from
# the training split only.

metadata = pd.read_csv(
    PROJECT_ROOT / "datasets" / "processed" / "metadata.csv"
)

train_metadata = metadata[
    metadata["split"] == "train"
]

class_counts = (
    train_metadata["class"]
    .value_counts()
    .reindex(CLASS_NAMES)
)

if class_counts.isna().any():
    raise ValueError("One or more training classes are missing.")

class_weights = (
    len(train_metadata)
    / (NUM_CLASSES * class_counts)
)

class_weights = torch.tensor(
    class_weights.values,
    dtype=torch.float32,
    device=DEVICE,
)

print("\nClass weights:")
for name, weight in zip(CLASS_NAMES, class_weights.cpu().tolist()):
    print(f"{name}: {weight:.4f}")


# ==================================================
# LOAD PRETRAINED MOBILENETV3
# ==================================================

print("\nLoading ImageNet pretrained MobileNetV3-Large...")

weights = MobileNet_V3_Large_Weights.DEFAULT

model = mobilenet_v3_large(
    weights=weights
)

# Replace final classification layer.
in_features = model.classifier[-1].in_features

model.classifier[-1] = nn.Linear(
    in_features,
    NUM_CLASSES
)

model = model.to(DEVICE)

print("Pretrained model loaded successfully.")


# ==================================================
# LOSS FUNCTION
# ==================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ==================================================
# TRAINING / VALIDATION FUNCTION
# ==================================================

def run_epoch(loader, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_targets.extend(
            labels.detach().cpu().tolist()
        )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "targets": all_targets,
        "predictions": all_predictions,
    }


# ==================================================
# FREEZE / UNFREEZE FUNCTIONS
# ==================================================

def freeze_backbone():

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def unfreeze_late_backbone():

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Fine-tune only the last three feature blocks.
    for block in list(model.features.children())[-3:]:
        for parameter in block.parameters():
            parameter.requires_grad = True

    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


# ==================================================
# TRAINING LOOP
# ==================================================

history = []

best_val_f1 = -1.0
best_checkpoint = OUTPUT_DIR / "best_grapeguard.pth"


def train_phase(phase_name, epochs, learning_rate):

    global best_val_f1

    optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=learning_rate,
        momentum=0.9,
        weight_decay=1e-4,
    )

    print("\n" + "=" * 55)
    print(phase_name)
    print("=" * 55)

    for epoch in range(1, epochs + 1):

        start_time = time.perf_counter()

        train_metrics = run_epoch(
            train_loader,
            optimizer
        )

        val_metrics = run_epoch(
            val_loader
        )

        elapsed = time.perf_counter() - start_time

        record = {
            "phase": phase_name,
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "time_seconds": elapsed,
        }

        history.append(record)

        print(
            f"\nEpoch {epoch}/{epochs} | "
            f"Time: {elapsed:.1f}s"
        )

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Train F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:

            best_val_f1 = val_metrics["macro_f1"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "best_val_macro_f1": best_val_f1,
                    "phase": phase_name,
                    "epoch": epoch,
                },
                best_checkpoint,
            )

            print("Best checkpoint saved.")


# ==================================================
# PHASE 1: TRAIN CLASSIFIER HEAD
# ==================================================

freeze_backbone()

train_phase(
    phase_name="Classifier Head Training",
    epochs=HEAD_EPOCHS,
    learning_rate=HEAD_LR,
)


# ==================================================
# PHASE 2: FINE-TUNE LAST FEATURE BLOCKS
# ==================================================

unfreeze_late_backbone()

train_phase(
    phase_name="Fine Tuning",
    epochs=FINETUNE_EPOCHS,
    learning_rate=FINETUNE_LR,
)


# ==================================================
# SAVE TRAINING HISTORY
# ==================================================

history_path = OUTPUT_DIR / "training_history.csv"

pd.DataFrame(history).to_csv(
    history_path,
    index=False
)

print("\nTraining history saved:", history_path)


# ==================================================
# LOAD BEST CHECKPOINT
# ==================================================

print("\nLoading best validation checkpoint...")

checkpoint = torch.load(
    best_checkpoint,
    map_location="cpu",
    weights_only=False,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()


# ==================================================
# FINAL TEST EVALUATION
# ==================================================

print("\nEvaluating on test dataset...")

test_metrics = run_epoch(
    test_loader
)

print("\nTEST RESULTS")
print("=" * 55)

print("Test Loss:", round(test_metrics["loss"], 4))
print("Test Accuracy:", round(test_metrics["accuracy"], 4))
print("Test Macro F1:", round(test_metrics["macro_f1"], 4))

report = classification_report(
    test_metrics["targets"],
    test_metrics["predictions"],
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    zero_division=0,
    output_dict=True,
)

print("\nClassification Report:")

print(
    classification_report(
        test_metrics["targets"],
        test_metrics["predictions"],
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)

report_path = OUTPUT_DIR / "classification_report.json"

with open(report_path, "w") as file:
    json.dump(report, file, indent=4)


# ==================================================
# CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    test_metrics["targets"],
    test_metrics["predictions"],
    labels=list(range(NUM_CLASSES)),
)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES,
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)


# ==================================================
# SAVE FINAL MODEL
# ==================================================

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": CLASS_NAMES,
        "image_size": 224,
        "architecture": "MobileNetV3-Large",
    },
    OUTPUT_DIR / "grapeguard_final.pth",
)

print("\n" + "=" * 55)
print("GRAPEGUARD TRAINING COMPLETED")
print("=" * 55)

print("Best checkpoint:", best_checkpoint)
print("Final model:", OUTPUT_DIR / "grapeguard_final.pth")
print("History:", history_path)
print("Classification report:", report_path)
print("Confusion matrix:", OUTPUT_DIR / "confusion_matrix.csv")
