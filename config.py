# -*- coding: utf-8 -*-
"""
Configuration file for CIFAR-10 CNN Project
All hyperparameters and settings in one place for easy experimentation.
"""

import os

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'saved_models')

# =============================================================================
# REPRODUCIBILITY
# =============================================================================
RANDOM_SEED = 42

# =============================================================================
# DATA PARAMETERS
# =============================================================================
IMG_HEIGHT = 32
IMG_WIDTH = 32
IMG_CHANNELS = 3
NUM_CLASSES = 10
VALIDATION_SPLIT = 0.2

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# =============================================================================
# DATA AUGMENTATION PARAMETERS
# =============================================================================
AUGMENTATION = {
    'rotation_range': 15,
    'width_shift_range': 0.1,
    'height_shift_range': 0.1,
    'horizontal_flip': True,
    'zoom_range': 0.1,
    'fill_mode': 'nearest'
}

# =============================================================================
# MODEL ARCHITECTURE PARAMETERS
# =============================================================================
# Convolutional blocks configuration: (filters, kernel_size, num_conv_layers)
CONV_BLOCKS = [
    {'filters': 32, 'kernel_size': 3, 'num_layers': 2},
    {'filters': 64, 'kernel_size': 3, 'num_layers': 2},
    {'filters': 128, 'kernel_size': 3, 'num_layers': 2},
]

# Dropout rates
CONV_DROPOUT_RATE = 0.25
DENSE_DROPOUT_RATE = 0.5

# Dense layer configuration
DENSE_UNITS = 512

# Whether to use batch normalization
USE_BATCH_NORM = True

# Whether to use global average pooling instead of flatten
USE_GLOBAL_AVG_POOL = True

# =============================================================================
# TRAINING PARAMETERS
# =============================================================================
BATCH_SIZE = 64
EPOCHS = 50
INITIAL_LEARNING_RATE = 0.001

# Learning rate schedule
USE_LR_SCHEDULE = True
LR_DECAY_FACTOR = 0.5
LR_DECAY_PATIENCE = 5
MIN_LEARNING_RATE = 1e-6

# Early stopping
USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 10

# Regularization
L2_WEIGHT_DECAY = 1e-4

# =============================================================================
# CALLBACKS
# =============================================================================
SAVE_BEST_ONLY = True
MONITOR_METRIC = 'val_accuracy'
