# CIFAR-10 CNN Image Classification

A comprehensive Convolutional Neural Network implementation for classifying images from the CIFAR-10 dataset.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)

## Table of Contents
- [Overview](#overview)
- [Background](#background)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Key Features](#key-features)

---

## Overview

This project implements a CNN to classify 32×32 color images into 10 categories:

| Class | Description |
|-------|-------------|
| 0 | Airplane |
| 1 | Automobile |
| 2 | Bird |
| 3 | Cat |
| 4 | Deer |
| 5 | Dog |
| 6 | Frog |
| 7 | Horse |
| 8 | Ship |
| 9 | Truck |

The CIFAR-10 dataset contains 60,000 images (50,000 training, 10,000 test).

---

## Background

Two architectures were evaluated: a baseline model following conventional VGG-style design principles (~75% accuracy) and an enhanced model incorporating batch normalization, strategic dropout, L2 weight decay, and data augmentation. The enhanced model achieved **85.64% test accuracy** — a ~10% improvement over the baseline.

---

## Project Structure

```
cifar10_cnn/
├── config.py                 # All hyperparameters and settings
├── main.py                   # Main execution script
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── data/
│   ├── __init__.py
│   └── data_loader.py        # Data loading and augmentation
│
├── models/
│   ├── __init__.py
│   ├── cnn_model.py          # Model architectures
│   ├── trainer.py            # Training logic with callbacks
│   └── evaluator.py          # Evaluation and analysis
│
├── utils/
│   ├── __init__.py
│   └── helpers.py            # Visualization and utility functions
│
├── outputs/                  # Training outputs and visualizations
│   └── [experiment_name]/
│       ├── training_history.png
│       ├── confusion_matrix.png
│       ├── misclassified_images.png
│       └── evaluation_results.json
│
└── saved_models/             # Saved model checkpoints
    └── [experiment_name]/
        ├── best_model.keras
        └── final_model.keras
```

---

## Installation

### Prerequisites
- Python 3.8+
- pip package manager

### Setup

1. Clone or download this project

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Usage

### Basic Training

Run the full pipeline with default settings:
```bash
python main.py
```

### Command Line Options

```bash
# Train for specific number of epochs
python main.py --epochs 30

# Train without data augmentation
python main.py --no-augmentation

# Use different model architecture
python main.py --model simple    # Baseline model
python main.py --model standard  # Default improved model
python main.py --model deep      # Deeper architecture

# Name your experiment
python main.py --experiment-name "my_experiment"

# Skip visualizations (faster)
python main.py --skip-visualizations

# Evaluate existing model only
python main.py --evaluate-only --model-path path/to/model.keras

# Compare model architectures
python main.py --compare-models
```

### Using Individual Components

```python
# Load data
from data import CIFAR10DataLoader
loader = CIFAR10DataLoader()
loader.load_data()

# Build model
from models import build_standard_cnn
model = build_standard_cnn()

# Train
from models import CNNTrainer
trainer = CNNTrainer(model, experiment_name="test")
trainer.compile_model()
trainer.train_with_augmentation(...)

# Evaluate
from models import CNNEvaluator
evaluator = CNNEvaluator(model)
results = evaluator.evaluate(x_test, y_test)
```

---

## Model Architecture

### Standard CNN (Default)

The improved architecture includes:

```
Input (32×32×3)
    │
    ▼
┌─────────────────────────┐
│ Conv Block 1            │
│ 2× Conv2D(32, 3×3)     │
│ + BatchNorm + ReLU      │
│ MaxPool(2×2)           │
│ Dropout(0.25)           │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│ Conv Block 2            │
│ 2× Conv2D(64, 3×3)     │
│ + BatchNorm + ReLU      │
│ MaxPool(2×2)           │
│ Dropout(0.25)           │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│ Conv Block 3            │
│ 2× Conv2D(128, 3×3)    │
│ + BatchNorm + ReLU      │
│ MaxPool(2×2)           │
│ Dropout(0.25)           │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│ Global Average Pooling  │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│ Dense(512) + BN + ReLU  │
│ Dropout(0.5)            │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│ Dense(10) + Softmax     │
└─────────────────────────┘
    │
    ▼
Output (10 classes)
```

### Key Improvements Over Basic CNN

| Feature | Basic CNN | Improved CNN |
|---------|-----------|--------------|
| Batch Normalization | ❌ | ✅ |
| Global Average Pooling | ❌ | ✅ |
| L2 Regularization | ❌ | ✅ |
| Data Augmentation | ❌ | ✅ |
| Learning Rate Scheduling | ❌ | ✅ |
| Early Stopping | ❌ | ✅ |
| Model Checkpointing | ❌ | ✅ |

---

## Results

### Model Performance

| Metric | Value |
|--------|-------|
| **Test Accuracy** | **85.64%** |
| Best Validation Accuracy | 86.64% |
| Test Loss | 0.589 |
| Macro F1-Score | 0.854 |
| Training Time (GPU) | ~32 min |
| Epochs (Early Stopped) | 47 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Airplane | 0.84 | 0.88 | 0.86 |
| Automobile | 0.90 | 0.96 | 0.93 |
| Bird | 0.83 | 0.83 | 0.83 |
| Cat | 0.83 | 0.67 | 0.74 |
| Deer | 0.88 | 0.84 | 0.86 |
| Dog | 0.90 | 0.70 | 0.78 |
| Frog | 0.82 | 0.94 | 0.87 |
| Horse | 0.83 | 0.93 | 0.87 |
| Ship | 0.94 | 0.89 | 0.91 |
| Truck | 0.83 | 0.94 | 0.89 |

### Training Curves

![Training History](results/training_history.png)

The training curves show:
- Training vs Validation loss convergence
- Accuracy improvement over epochs
- Model reached ~86% validation accuracy by epoch 47

### Confusion Matrix Analysis

![Confusion Matrix](results/confusion_matrix.png)

Most confused class pairs from evaluation:
- **Dog → Cat**: 90 misclassifications
- **Dog → Horse**: 87 misclassifications  
- **Cat → Dog**: 64 misclassifications
- **Cat → Frog**: 64 misclassifications
- **Cat → Bird**: 55 misclassifications

These patterns reflect the visual similarity between animal classes in low-resolution images.

### Misclassified Samples

![Misclassified Images](results/misclassified_images.png)

Examples of misclassified images showing challenging cases where even humans might struggle with 32×32 resolution.

---

## Key Features

### 1. Reproducibility
- Fixed random seeds across all libraries
- Deterministic data splits
- Logged hyperparameters

### 2. Data Augmentation
- Random rotation (±15°)
- Width/height shifts (±10%)
- Horizontal flipping
- Zoom (±10%)

### 3. Training Callbacks
- **ModelCheckpoint**: Saves best model based on validation accuracy
- **EarlyStopping**: Prevents overfitting
- **ReduceLROnPlateau**: Adaptive learning rate
- **CSVLogger**: Training log for analysis
- **TensorBoard**: Real-time monitoring

### 4. Comprehensive Evaluation
- Per-class precision, recall, F1-score
- Confusion matrix visualization
- Misclassified sample analysis
- Confidence distribution analysis
- Learned filter visualization
- Feature map visualization

---

## Configuration

All hyperparameters are centralized in `config.py`:

```python
# Key settings
BATCH_SIZE = 64
EPOCHS = 50
INITIAL_LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Architecture
USE_BATCH_NORM = True
USE_GLOBAL_AVG_POOL = True
CONV_DROPOUT_RATE = 0.25
DENSE_DROPOUT_RATE = 0.5

# Regularization
L2_WEIGHT_DECAY = 1e-4

# Callbacks
USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 10
USE_LR_SCHEDULE = True
```

---

## Acknowledgments

- CIFAR-10 dataset: [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
- TensorFlow/Keras documentation
