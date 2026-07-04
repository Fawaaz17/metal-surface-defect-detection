import os

# Base directory paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Train and Validation paths
# The dataset has dataset/train/images and dataset/validation/images
TRAIN_DIR = os.path.join(DATASET_DIR, "train", "images")
VAL_DIR = os.path.join(DATASET_DIR, "validation", "images")

# Output directory paths
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_OUT_DIR = os.path.join(OUTPUTS_DIR, "models")
PLOTS_OUT_DIR = os.path.join(OUTPUTS_DIR, "plots")
RESULTS_OUT_DIR = os.path.join(OUTPUTS_DIR, "results")
PREDICTIONS_OUT_DIR = os.path.join(OUTPUTS_DIR, "predictions")

# Ensure output directories exist
for folder in [MODELS_OUT_DIR, PLOTS_OUT_DIR, RESULTS_OUT_DIR, PREDICTIONS_OUT_DIR]:
    os.makedirs(folder, exist_ok=True)

# Image parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Target classes matching folder names
CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 20
DEFAULT_LR = 1e-3
FINE_TUNE_LR = 1e-5

# Callbacks configuration
EARLY_STOPPING_PATIENCE = 5
PLATEAU_REDUCTION_FACTOR = 0.2
PLATEAU_PATIENCE = 3
