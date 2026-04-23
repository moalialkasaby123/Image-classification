"""
Step 2 -- Data Preprocessing & Augmentation (PyTorch).

Provides:
  - train_transform  : preprocessing + augmentation (for training)
  - test_transform   : preprocessing only (for validation/test)
  - load_datasets()  : returns DataLoaders for train, val, test
"""

import os
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from config import TRAIN_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT

# --- Augmentation + Normalization (training) ---
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- Normalization only (val / test) ---
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_datasets():
    """Return (train_loader, val_loader, test_loader, class_names)."""
    print("=" * 55)
    print("  STEP 2: Loading & Preprocessing Data")
    print("=" * 55)

    full_train = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    class_names = full_train.classes
    print(f"  Classes: {class_names}")

    # Split into train / validation
    val_size = int(len(full_train) * VALIDATION_SPLIT)
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(full_train, [train_size, val_size])

    # Override transform for validation subset (no augmentation)
    val_set_clean = datasets.ImageFolder(TRAIN_DIR, transform=test_transform)
    val_set_clean = random_split(val_set_clean, [train_size, val_size])[1]

    test_set = datasets.ImageFolder(TEST_DIR, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set_clean, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"  Train: {train_size}  Val: {val_size}  Test: {len(test_set)}")
    print("[OK] Data loaded.\n")
    return train_loader, val_loader, test_loader, class_names


if __name__ == "__main__":
    load_datasets()
