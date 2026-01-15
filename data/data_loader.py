# -*- coding: utf-8 -*-
"""
Data loading and preprocessing module for CIFAR-10.
Handles data loading, normalization, splitting, and augmentation.
"""

import numpy as np
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    NUM_CLASSES, VALIDATION_SPLIT, AUGMENTATION, 
    BATCH_SIZE, RANDOM_SEED
)


class CIFAR10DataLoader:
    """
    Handles all data loading, preprocessing, and augmentation for CIFAR-10.
    """
    
    def __init__(self):
        self.x_train = None
        self.y_train = None
        self.x_val = None
        self.y_val = None
        self.x_test = None
        self.y_test = None
        self.train_generator = None
        self.data_loaded = False
        
    def load_data(self):
        """
        Load CIFAR-10 dataset and perform train/validation split.
        """
        print("Loading CIFAR-10 dataset...")
        
        # Load raw data
        (x_train_full, y_train_full), (x_test, y_test) = cifar10.load_data()
        
        # Normalize pixel values to [0, 1]
        x_train_full = x_train_full.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # Convert labels to one-hot encoding
        y_train_full = to_categorical(y_train_full, NUM_CLASSES)
        y_test = to_categorical(y_test, NUM_CLASSES)
        
        # Create reproducible train/validation split
        np.random.seed(RANDOM_SEED)
        num_samples = len(x_train_full)
        indices = np.random.permutation(num_samples)
        val_size = int(num_samples * VALIDATION_SPLIT)
        
        val_indices = indices[:val_size]
        train_indices = indices[val_size:]
        
        # Split the data
        self.x_train = x_train_full[train_indices]
        self.y_train = y_train_full[train_indices]
        self.x_val = x_train_full[val_indices]
        self.y_val = y_train_full[val_indices]
        self.x_test = x_test
        self.y_test = y_test
        
        self.data_loaded = True
        
        # Print dataset statistics
        self._print_data_stats()
        
        return self
    
    def _print_data_stats(self):
        """Print dataset statistics."""
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        print(f"Training samples:   {len(self.x_train):,}")
        print(f"Validation samples: {len(self.x_val):,}")
        print(f"Test samples:       {len(self.x_test):,}")
        print(f"Image shape:        {self.x_train[0].shape}")
        print(f"Number of classes:  {NUM_CLASSES}")
        print(f"Pixel value range:  [{self.x_train.min():.2f}, {self.x_train.max():.2f}]")
        print("="*60 + "\n")
    
    def create_augmented_generator(self):
        """
        Create data augmentation generator for training.
        
        Returns:
            ImageDataGenerator configured with augmentation parameters
        """
        if not self.data_loaded:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        print("Setting up data augmentation...")
        print(f"  Rotation range: ±{AUGMENTATION['rotation_range']}°")
        print(f"  Width shift: ±{AUGMENTATION['width_shift_range']*100}%")
        print(f"  Height shift: ±{AUGMENTATION['height_shift_range']*100}%")
        print(f"  Horizontal flip: {AUGMENTATION['horizontal_flip']}")
        print(f"  Zoom range: ±{AUGMENTATION['zoom_range']*100}%")
        
        train_datagen = ImageDataGenerator(
            rotation_range=AUGMENTATION['rotation_range'],
            width_shift_range=AUGMENTATION['width_shift_range'],
            height_shift_range=AUGMENTATION['height_shift_range'],
            horizontal_flip=AUGMENTATION['horizontal_flip'],
            zoom_range=AUGMENTATION['zoom_range'],
            fill_mode=AUGMENTATION['fill_mode']
        )
        
        # Fit the generator on training data (needed for some augmentations)
        train_datagen.fit(self.x_train)
        
        # Create the generator
        self.train_generator = train_datagen.flow(
            self.x_train, self.y_train,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=RANDOM_SEED
        )
        
        return self.train_generator
    
    def get_train_data(self):
        """Get training data."""
        return self.x_train, self.y_train
    
    def get_val_data(self):
        """Get validation data."""
        return self.x_val, self.y_val
    
    def get_test_data(self):
        """Get test data."""
        return self.x_test, self.y_test
    
    def get_steps_per_epoch(self):
        """Calculate steps per epoch for generator-based training."""
        return len(self.x_train) // BATCH_SIZE


def visualize_augmentation(data_loader, num_samples=8):
    """
    Visualize the effect of data augmentation on sample images.
    
    Args:
        data_loader: CIFAR10DataLoader instance with loaded data
        num_samples: Number of augmented versions to show per image
    """
    import matplotlib.pyplot as plt
    from config import CLASS_NAMES
    
    if not data_loader.data_loaded:
        raise ValueError("Data not loaded.")
    
    # Create augmentation generator
    datagen = ImageDataGenerator(
        rotation_range=AUGMENTATION['rotation_range'],
        width_shift_range=AUGMENTATION['width_shift_range'],
        height_shift_range=AUGMENTATION['height_shift_range'],
        horizontal_flip=AUGMENTATION['horizontal_flip'],
        zoom_range=AUGMENTATION['zoom_range'],
        fill_mode=AUGMENTATION['fill_mode']
    )
    
    # Pick a random image
    idx = np.random.randint(len(data_loader.x_train))
    img = data_loader.x_train[idx]
    label = np.argmax(data_loader.y_train[idx])
    
    # Generate augmented versions
    img_batch = np.expand_dims(img, 0)
    
    fig, axes = plt.subplots(2, num_samples//2 + 1, figsize=(14, 6))
    axes = axes.flatten()
    
    # Original image
    axes[0].imshow(img)
    axes[0].set_title(f'Original\n({CLASS_NAMES[label]})', fontweight='bold')
    axes[0].axis('off')
    
    # Augmented versions
    aug_iter = datagen.flow(img_batch, batch_size=1)
    for i in range(1, num_samples + 1):
        aug_img = next(aug_iter)[0]
        axes[i].imshow(aug_img)
        axes[i].set_title(f'Augmented {i}')
        axes[i].axis('off')
    
    # Hide extra subplots
    for i in range(num_samples + 1, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Data Augmentation Examples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


# For direct testing
if __name__ == "__main__":
    loader = CIFAR10DataLoader()
    loader.load_data()
    loader.create_augmented_generator()
    
    # Visualize augmentation
    visualize_augmentation(loader)
