# -*- coding: utf-8 -*-
"""
CNN Model Architecture for CIFAR-10 Classification.
Implements an improved architecture with batch normalization,
dropout, and optional global average pooling.
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout, Flatten,
    BatchNormalization, GlobalAveragePooling2D, Input,
    Activation, Add
)
from tensorflow.keras.regularizers import l2

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS, NUM_CLASSES,
    CONV_BLOCKS, CONV_DROPOUT_RATE, DENSE_DROPOUT_RATE,
    DENSE_UNITS, USE_BATCH_NORM, USE_GLOBAL_AVG_POOL,
    L2_WEIGHT_DECAY
)


def create_conv_block(x, filters, kernel_size, num_layers, block_num, 
                      use_batch_norm=True, dropout_rate=0.25, weight_decay=1e-4):
    """
    Create a convolutional block with multiple conv layers.
    
    Args:
        x: Input tensor
        filters: Number of filters for conv layers
        kernel_size: Size of the convolutional kernel
        num_layers: Number of conv layers in this block
        block_num: Block number for naming
        use_batch_norm: Whether to use batch normalization
        dropout_rate: Dropout rate after pooling
        weight_decay: L2 regularization factor
        
    Returns:
        Output tensor after the conv block
    """
    for i in range(num_layers):
        x = Conv2D(
            filters=filters,
            kernel_size=(kernel_size, kernel_size),
            padding='same',
            kernel_regularizer=l2(weight_decay),
            kernel_initializer='he_normal',
            name=f'conv{block_num}_{i+1}'
        )(x)
        
        if use_batch_norm:
            x = BatchNormalization(name=f'bn{block_num}_{i+1}')(x)
        
        x = Activation('relu', name=f'relu{block_num}_{i+1}')(x)
    
    x = MaxPooling2D(pool_size=(2, 2), name=f'pool{block_num}')(x)
    x = Dropout(dropout_rate, name=f'dropout{block_num}')(x)
    
    return x


def build_standard_cnn():
    """
    Build the standard improved CNN model.
    
    Architecture:
    - Multiple convolutional blocks with batch norm
    - Global average pooling or flatten
    - Dense layers with dropout
    - Softmax output
    
    Returns:
        Compiled Keras model
    """
    print("\nBuilding Standard CNN Architecture...")
    print("-" * 50)
    
    # Input layer
    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), name='input')
    x = inputs
    
    # Convolutional blocks
    for i, block_config in enumerate(CONV_BLOCKS):
        print(f"Block {i+1}: {block_config['num_layers']} Conv layers, "
              f"{block_config['filters']} filters, "
              f"{block_config['kernel_size']}x{block_config['kernel_size']} kernel")
        
        x = create_conv_block(
            x,
            filters=block_config['filters'],
            kernel_size=block_config['kernel_size'],
            num_layers=block_config['num_layers'],
            block_num=i+1,
            use_batch_norm=USE_BATCH_NORM,
            dropout_rate=CONV_DROPOUT_RATE,
            weight_decay=L2_WEIGHT_DECAY
        )
    
    # Transition from conv to dense
    if USE_GLOBAL_AVG_POOL:
        print("Using Global Average Pooling")
        x = GlobalAveragePooling2D(name='global_avg_pool')(x)
    else:
        print("Using Flatten")
        x = Flatten(name='flatten')(x)
    
    # Dense layers
    print(f"Dense layer: {DENSE_UNITS} units")
    x = Dense(
        DENSE_UNITS,
        kernel_regularizer=l2(L2_WEIGHT_DECAY),
        kernel_initializer='he_normal',
        name='dense1'
    )(x)
    
    if USE_BATCH_NORM:
        x = BatchNormalization(name='bn_dense')(x)
    
    x = Activation('relu', name='relu_dense')(x)
    x = Dropout(DENSE_DROPOUT_RATE, name='dropout_dense')(x)
    
    # Output layer
    outputs = Dense(NUM_CLASSES, activation='softmax', name='output')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='CIFAR10_CNN')
    
    print("-" * 50)
    print("Model built successfully!\n")
    
    return model


def build_simple_cnn():
    """
    Build a simpler CNN for comparison (baseline model).
    Similar to the original code structure.
    
    Returns:
        Keras model (not compiled)
    """
    print("\nBuilding Simple CNN (Baseline)...")
    
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same',
               input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Dense layers
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation='softmax')
    ], name='Simple_CNN_Baseline')
    
    return model


def build_deep_cnn():
    """
    Build a deeper CNN for potentially better performance.
    
    Returns:
        Keras model (not compiled)
    """
    print("\nBuilding Deep CNN Architecture...")
    
    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    x = inputs
    
    # Block 1: 32 filters
    for i in range(2):
        x = Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(L2_WEIGHT_DECAY))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.2)(x)
    
    # Block 2: 64 filters
    for i in range(2):
        x = Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(L2_WEIGHT_DECAY))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.3)(x)
    
    # Block 3: 128 filters
    for i in range(2):
        x = Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2(L2_WEIGHT_DECAY))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)
    x = Dropout(0.4)(x)
    
    # Block 4: 256 filters
    for i in range(2):
        x = Conv2D(256, (3, 3), padding='same', kernel_regularizer=l2(L2_WEIGHT_DECAY))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    
    # Dense layers
    x = Dense(512, kernel_regularizer=l2(L2_WEIGHT_DECAY))(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.5)(x)
    
    outputs = Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='Deep_CNN')
    
    return model


def compare_architectures():
    """
    Print comparison of different architecture sizes.
    """
    print("\n" + "="*70)
    print("ARCHITECTURE COMPARISON")
    print("="*70)
    
    architectures = {
        'Simple (Baseline)': build_simple_cnn(),
        'Standard (Improved)': build_standard_cnn(),
        'Deep': build_deep_cnn()
    }
    
    comparison_data = []
    
    for name, model in architectures.items():
        params = model.count_params()
        num_layers = len(model.layers)
        conv_layers = len([l for l in model.layers if 'conv' in l.name.lower()])
        
        comparison_data.append({
            'name': name,
            'params': params,
            'layers': num_layers,
            'conv_layers': conv_layers
        })
        
        print(f"\n{name}:")
        print(f"  Total Parameters: {params:,}")
        print(f"  Total Layers: {num_layers}")
        print(f"  Conv Layers: {conv_layers}")
    
    print("\n" + "="*70)
    
    return comparison_data


# For direct testing
if __name__ == "__main__":
    # Build and display model summary
    model = build_standard_cnn()
    model.summary()
    
    print("\n")
    compare_architectures()
