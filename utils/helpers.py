# -*- coding: utf-8 -*-
"""
Utility functions for the CIFAR-10 CNN project.
Handles reproducibility, visualization, and evaluation metrics.
"""

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf


def set_seeds(seed=42):
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Integer seed value
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    
    # For even more determinism (may slow down training)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    
    print(f"Random seeds set to {seed} for reproducibility")


def plot_sample_images(x_data, y_data, class_names, num_samples=16, save_path=None):
    """
    Plot a grid of sample images from the dataset.
    
    Args:
        x_data: Image data array
        y_data: Label data array
        class_names: List of class name strings
        num_samples: Number of images to display
        save_path: Optional path to save the figure
    """
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes = axes.flatten()
    
    indices = np.random.choice(len(x_data), num_samples, replace=False)
    
    for i, idx in enumerate(indices):
        axes[i].imshow(x_data[idx])
        label = y_data[idx]
        if len(label.shape) > 0:  # One-hot encoded
            label = np.argmax(label)
        axes[i].set_title(class_names[label], fontsize=10)
        axes[i].axis('off')
    
    # Hide empty subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Sample Images from CIFAR-10', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Sample images saved to {save_path}")
    
    plt.show()


def plot_training_history(history, save_path=None):
    """
    Plot training and validation loss/accuracy curves.
    
    Args:
        history: Keras History object from model.fit()
        save_path: Optional path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title('Model Loss Over Epochs', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_title('Model Accuracy Over Epochs', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend(loc='lower right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    Plot a detailed confusion matrix with percentages.
    
    Args:
        y_true: True labels (can be one-hot or integer)
        y_pred: Predicted labels (can be probabilities or integer)
        class_names: List of class name strings
        save_path: Optional path to save the figure
    """
    # Convert from one-hot if necessary
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot heatmap
    sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={'label': 'Percentage (%)'})
    
    ax.set_title('Confusion Matrix (Normalized %)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    # Rotate labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()
    
    return cm


def print_classification_report(y_true, y_pred, class_names):
    """
    Print detailed classification metrics per class.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class name strings
    """
    # Convert from one-hot if necessary
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(report)
    
    return report


def visualize_filters(model, layer_index=0, save_path=None):
    """
    Visualize the learned filters from a convolutional layer.
    
    Args:
        model: Trained Keras model
        layer_index: Index of the conv layer to visualize
        save_path: Optional path to save the figure
    """
    # Get the weights of the specified layer
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name.lower()]
    
    if layer_index >= len(conv_layers):
        print(f"Only {len(conv_layers)} conv layers available")
        return
    
    weights = conv_layers[layer_index].get_weights()[0]
    
    # Normalize weights for visualization
    w_min, w_max = weights.min(), weights.max()
    weights = (weights - w_min) / (w_max - w_min)
    
    # Get number of filters
    n_filters = weights.shape[3]
    grid_size = int(np.ceil(np.sqrt(n_filters)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes = axes.flatten()
    
    for i in range(n_filters):
        # For RGB filters, show the filter directly
        if weights.shape[2] == 3:
            axes[i].imshow(weights[:, :, :, i])
        else:
            # For filters on feature maps, show grayscale average
            axes[i].imshow(weights[:, :, 0, i], cmap='viridis')
        axes[i].axis('off')
    
    # Hide empty subplots
    for i in range(n_filters, len(axes)):
        axes[i].axis('off')
    
    layer_name = conv_layers[layer_index].name
    plt.suptitle(f'Learned Filters - Layer: {layer_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Filter visualization saved to {save_path}")
    
    plt.show()


def visualize_feature_maps(model, image, layer_indices=None, save_path=None):
    """
    Visualize feature maps (activations) for a given input image.
    
    Args:
        model: Trained Keras model
        image: Single input image (32, 32, 3)
        layer_indices: List of layer indices to visualize (default: first 3 conv layers)
        save_path: Optional path to save the figure
    """
    from tensorflow.keras.models import Model
    
    # Get conv layer outputs
    conv_layers = [layer for layer in model.layers if 'conv' in layer.name.lower()]
    
    if layer_indices is None:
        layer_indices = list(range(min(3, len(conv_layers))))
    
    # Create a model that outputs feature maps
    layer_outputs = [conv_layers[i].output for i in layer_indices]
    feature_map_model = Model(inputs=model.input, outputs=layer_outputs)
    
    # Get feature maps
    img_tensor = np.expand_dims(image, axis=0)
    feature_maps = feature_map_model.predict(img_tensor, verbose=0)
    
    if not isinstance(feature_maps, list):
        feature_maps = [feature_maps]
    
    # Plot feature maps for each layer
    for layer_idx, fmaps in zip(layer_indices, feature_maps):
        n_features = min(16, fmaps.shape[3])  # Show max 16 feature maps
        grid_size = int(np.ceil(np.sqrt(n_features)))
        
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
        axes = axes.flatten()
        
        for i in range(n_features):
            axes[i].imshow(fmaps[0, :, :, i], cmap='viridis')
            axes[i].axis('off')
        
        for i in range(n_features, len(axes)):
            axes[i].axis('off')
        
        layer_name = conv_layers[layer_idx].name
        plt.suptitle(f'Feature Maps - Layer: {layer_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            path = save_path.replace('.png', f'_{layer_name}.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
        
        plt.show()


def plot_misclassified_images(x_test, y_true, y_pred, class_names, num_samples=16, save_path=None):
    """
    Display misclassified images with their true and predicted labels.
    
    Args:
        x_test: Test images
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class name strings
        num_samples: Number of misclassified images to show
        save_path: Optional path to save the figure
    """
    # Convert from one-hot if necessary
    if len(y_true.shape) > 1:
        y_true = np.argmax(y_true, axis=1)
    if len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    # Find misclassified indices
    misclassified_idx = np.where(y_true != y_pred)[0]
    
    if len(misclassified_idx) == 0:
        print("No misclassified images found!")
        return
    
    # Sample from misclassified
    num_samples = min(num_samples, len(misclassified_idx))
    sample_idx = np.random.choice(misclassified_idx, num_samples, replace=False)
    
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(14, 14))
    axes = axes.flatten()
    
    for i, idx in enumerate(sample_idx):
        axes[i].imshow(x_test[idx])
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}', 
                         fontsize=9, color='red')
        axes[i].axis('off')
    
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Misclassified Images Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Misclassified images saved to {save_path}")
    
    plt.show()


def get_model_summary_stats(model):
    """
    Get detailed statistics about the model architecture.
    
    Args:
        model: Keras model
        
    Returns:
        Dictionary with model statistics
    """
    total_params = model.count_params()
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    # Count layers by type
    layer_counts = {}
    for layer in model.layers:
        layer_type = layer.__class__.__name__
        layer_counts[layer_type] = layer_counts.get(layer_type, 0) + 1
    
    stats = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': non_trainable_params,
        'total_layers': len(model.layers),
        'layer_counts': layer_counts
    }
    
    print("\n" + "="*60)
    print("MODEL STATISTICS")
    print("="*60)
    print(f"Total Parameters:       {total_params:,}")
    print(f"Trainable Parameters:   {trainable_params:,}")
    print(f"Non-trainable Params:   {non_trainable_params:,}")
    print(f"Total Layers:           {len(model.layers)}")
    print("\nLayer Distribution:")
    for layer_type, count in layer_counts.items():
        print(f"  {layer_type}: {count}")
    print("="*60 + "\n")
    
    return stats
