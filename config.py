"""
Configuration for the Image Classification Project.
All hyper-parameters, paths, and settings.
"""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

for d in [DATA_DIR, MODEL_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Dataset (Intel Image Classification — 6 classes)
KAGGLE_DATASET = "puneet6060/intel-image-classification"
NUM_CLASSES = 6
CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

# Image
IMG_SIZE = 150

# Training
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5
VALIDATION_SPLIT = 0.2

# Model save paths
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_scratch.pth")
TRANSFER_MODEL_PATH = os.path.join(MODEL_DIR, "transfer_mobilenetv2.pth")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
STATS_PATH = os.path.join(MODEL_DIR, "training_stats.json")
