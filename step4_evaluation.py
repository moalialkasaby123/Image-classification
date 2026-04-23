"""
Step 4 -- Model Evaluation & Visualization (PyTorch).

Provides:
  - plot_training_history()  : accuracy/loss curves
  - plot_confusion_matrix()  : heatmap confusion matrix
  - compare_models()         : side-by-side comparison chart
  - evaluate_model()         : full evaluation pipeline
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import torch
from config import PLOTS_DIR


def plot_training_history(history, model_name="Model"):
    """Plot train/val accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(history["train_acc"], label="Train", linewidth=2)
    axes[0].plot(history["val_acc"], label="Val", linewidth=2)
    axes[0].set_title(f"{model_name} - Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history["train_loss"], label="Train", linewidth=2)
    axes[1].plot(history["val_loss"], label="Val", linewidth=2)
    axes[1].set_title(f"{model_name} - Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{model_name.lower().replace(' ', '_')}_history.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrix(y_true, y_pred, class_names, model_name="Model"):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"{model_name} - Confusion Matrix", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{model_name.lower().replace(' ', '_')}_confusion.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def compare_models(hist_a, hist_b, name_a="CNN Scratch", name_b="Transfer"):
    """Side-by-side validation accuracy/loss comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(hist_a["val_acc"], label=name_a, linewidth=2)
    axes[0].plot(hist_b["val_acc"], label=name_b, linewidth=2, linestyle="--")
    axes[0].set_title("Val Accuracy Comparison", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist_a["val_loss"], label=name_a, linewidth=2)
    axes[1].plot(hist_b["val_loss"], label=name_b, linewidth=2, linestyle="--")
    axes[1].set_title("Val Loss Comparison", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def evaluate_model(model, test_loader, class_names, device, model_name="Model"):
    """Run predictions, print classification report, return accuracy."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = accuracy_score(y_true, y_pred)

    print(f"\n  {model_name} Test Accuracy: {acc*100:.2f}%")
    print(classification_report(y_true, y_pred, target_names=class_names))
    plot_confusion_matrix(y_true, y_pred, class_names, model_name)
    return acc
