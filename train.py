"""
Master Training Pipeline (PyTorch).

Runs end-to-end:
  1. Download dataset
  2. Preprocess & augment
  3. Train CNN from scratch
  4. Train Transfer Learning model (2-phase)
  5. Evaluate, compare, save best model
"""

import json
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from config import (
    EPOCHS, LEARNING_RATE, FINE_TUNE_LR,
    CNN_MODEL_PATH, TRANSFER_MODEL_PATH, BEST_MODEL_PATH,
    CLASS_NAMES_PATH, STATS_PATH,
)
from step1_download_dataset import download_dataset
from step2_preprocessing import load_datasets
from step3a_cnn_scratch import CNNScratch
from step3b_transfer_learning import build_transfer_model, unfreeze_for_fine_tuning
from step4_evaluation import (
    evaluate_model, plot_training_history, compare_models,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def train_model(model, train_loader, val_loader, epochs, lr, model_name):
    """Train a model and return the history dict."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_val_acc = 0

    print(f"\n  Training {model_name} for {epochs} epochs (LR={lr})...")
    for epoch in range(epochs):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc = validate(model, val_loader, criterion, device)
        scheduler.step(v_loss)

        history["train_acc"].append(round(t_acc, 4))
        history["val_acc"].append(round(v_acc, 4))
        history["train_loss"].append(round(t_loss, 4))
        history["val_loss"].append(round(v_loss, 4))

        if v_acc > best_val_acc:
            best_val_acc = v_acc

        print(f"    Epoch {epoch+1:>2}/{epochs}  "
              f"loss={t_loss:.4f}  acc={t_acc:.4f}  "
              f"val_loss={v_loss:.4f}  val_acc={v_acc:.4f}")

    return history


def main():
    print("\n" + "=" * 55)
    print("  DEEP LEARNING IMAGE CLASSIFICATION PIPELINE")
    print("=" * 55 + "\n")

    # 1. Download
    download_dataset()

    # 2. Load data
    train_loader, val_loader, test_loader, class_names = load_datasets()

    # 3A. Train CNN from scratch
    cnn = CNNScratch(num_classes=len(class_names))
    hist_cnn = train_model(cnn, train_loader, val_loader, EPOCHS, LEARNING_RATE, "CNN_Scratch")
    torch.save(cnn.state_dict(), CNN_MODEL_PATH)
    plot_training_history(hist_cnn, "CNN_Scratch")

    # 3B. Transfer Learning (Phase 1: frozen base)
    transfer = build_transfer_model(num_classes=len(class_names))
    hist_t1 = train_model(transfer, train_loader, val_loader, 10, LEARNING_RATE, "Transfer_Phase1")

    # Phase 2: unfreeze + fine-tune
    transfer = unfreeze_for_fine_tuning(transfer)
    hist_t2 = train_model(transfer, train_loader, val_loader, EPOCHS - 10, FINE_TUNE_LR, "Transfer_Phase2")

    # Merge histories
    hist_transfer = {k: hist_t1[k] + hist_t2[k] for k in hist_t1}
    torch.save(transfer.state_dict(), TRANSFER_MODEL_PATH)
    plot_training_history(hist_transfer, "Transfer_MobileNetV2")

    # 4. Evaluate both
    acc_cnn = evaluate_model(cnn, test_loader, class_names, device, "CNN_Scratch")
    acc_transfer = evaluate_model(transfer, test_loader, class_names, device, "Transfer_MobileNetV2")
    compare_models(hist_cnn, hist_transfer)

    # 5. Save best model + metadata
    winner = "Transfer_MobileNetV2" if acc_transfer >= acc_cnn else "CNN_Scratch"
    src = TRANSFER_MODEL_PATH if acc_transfer >= acc_cnn else CNN_MODEL_PATH
    shutil.copy2(src, BEST_MODEL_PATH)

    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f)

    hist_cnn["test_accuracy"] = round(acc_cnn, 4)
    hist_transfer["test_accuracy"] = round(acc_transfer, 4)
    with open(STATS_PATH, "w") as f:
        json.dump({"cnn_scratch": hist_cnn, "transfer_mobilenetv2": hist_transfer}, f)

    print(f"\n  CNN Accuracy:      {acc_cnn*100:.2f}%")
    print(f"  Transfer Accuracy: {acc_transfer*100:.2f}%")
    print(f"  Winner: {winner}")
    print(f"  Best model saved to: {BEST_MODEL_PATH}")
    print("\n  PIPELINE COMPLETE\n")


if __name__ == "__main__":
    main()
