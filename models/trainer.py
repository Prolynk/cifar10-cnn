# -*- coding: utf-8 -*-
"""
Training module for CIFAR-10 CNN.
Handles model compilation, training with callbacks, and checkpointing.
"""

import os
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    TensorBoard, CSVLogger, LearningRateScheduler
)
from datetime import datetime

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    BATCH_SIZE, EPOCHS, INITIAL_LEARNING_RATE,
    USE_LR_SCHEDULE, LR_DECAY_FACTOR, LR_DECAY_PATIENCE, MIN_LEARNING_RATE,
    USE_EARLY_STOPPING, EARLY_STOPPING_PATIENCE,
    SAVE_BEST_ONLY, MONITOR_METRIC,
    MODEL_DIR, OUTPUT_DIR
)


class CNNTrainer:
    """
    Handles training of CNN models with proper callbacks and logging.
    """
    
    def __init__(self, model, experiment_name=None):
        """
        Initialize the trainer.
        
        Args:
            model: Compiled or uncompiled Keras model
            experiment_name: Name for this training run (for logging)
        """
        self.model = model
        self.history = None
        self.training_time = None
        
        # Generate experiment name if not provided
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"cifar10_cnn_{timestamp}"
        
        self.experiment_name = experiment_name
        
        # Create directories for this experiment
        self.experiment_dir = os.path.join(OUTPUT_DIR, experiment_name)
        self.checkpoint_dir = os.path.join(MODEL_DIR, experiment_name)
        
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        print(f"Experiment: {experiment_name}")
        print(f"Output directory: {self.experiment_dir}")
        print(f"Checkpoint directory: {self.checkpoint_dir}")
    
    def compile_model(self, learning_rate=None):
        """
        Compile the model with optimizer and loss function.
        
        Args:
            learning_rate: Initial learning rate (uses config default if None)
        """
        if learning_rate is None:
            learning_rate = INITIAL_LEARNING_RATE
        
        optimizer = Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\nModel compiled with:")
        print(f"  Optimizer: Adam")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Loss: Categorical Crossentropy")
    
    def _create_callbacks(self):
        """
        Create training callbacks for checkpointing, early stopping, etc.
        
        Returns:
            List of Keras callbacks
        """
        callbacks = []
        
        # Model checkpoint - save best model
        checkpoint_path = os.path.join(
            self.checkpoint_dir, 
            'best_model.keras'
        )
        checkpoint_callback = ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=MONITOR_METRIC,
            mode='max',
            save_best_only=SAVE_BEST_ONLY,
            save_weights_only=False,
            verbose=1
        )
        callbacks.append(checkpoint_callback)
        print(f"  - ModelCheckpoint: Saving best model to {checkpoint_path}")
        
        # Early stopping
        if USE_EARLY_STOPPING:
            early_stopping = EarlyStopping(
                monitor=MONITOR_METRIC,
                mode='max',
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stopping)
            print(f"  - EarlyStopping: Patience = {EARLY_STOPPING_PATIENCE} epochs")
        
        # Learning rate reduction on plateau
        if USE_LR_SCHEDULE:
            lr_reducer = ReduceLROnPlateau(
                monitor='val_loss',
                mode='min',
                factor=LR_DECAY_FACTOR,
                patience=LR_DECAY_PATIENCE,
                min_lr=MIN_LEARNING_RATE,
                verbose=1
            )
            callbacks.append(lr_reducer)
            print(f"  - ReduceLROnPlateau: Factor = {LR_DECAY_FACTOR}, "
                  f"Patience = {LR_DECAY_PATIENCE}")
        
        # CSV logging
        csv_path = os.path.join(self.experiment_dir, 'training_log.csv')
        csv_logger = CSVLogger(csv_path, append=False)
        callbacks.append(csv_logger)
        print(f"  - CSVLogger: Logging to {csv_path}")
        
        # TensorBoard logging (optional)
        tensorboard_dir = os.path.join(self.experiment_dir, 'tensorboard')
        tensorboard_callback = TensorBoard(
            log_dir=tensorboard_dir,
            histogram_freq=1,
            write_graph=True
        )
        callbacks.append(tensorboard_callback)
        print(f"  - TensorBoard: Logging to {tensorboard_dir}")
        
        return callbacks
    
    def train(self, x_train, y_train, x_val, y_val, epochs=None, batch_size=None):
        """
        Train the model on provided data (without augmentation).
        
        Args:
            x_train: Training images
            y_train: Training labels
            x_val: Validation images
            y_val: Validation labels
            epochs: Number of epochs (uses config default if None)
            batch_size: Batch size (uses config default if None)
            
        Returns:
            Training history
        """
        if epochs is None:
            epochs = EPOCHS
        if batch_size is None:
            batch_size = BATCH_SIZE
        
        print("\n" + "="*60)
        print("STARTING TRAINING (Without Augmentation)")
        print("="*60)
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Training samples: {len(x_train)}")
        print(f"Validation samples: {len(x_val)}")
        
        print("\nCallbacks:")
        callbacks = self._create_callbacks()
        
        print("\n" + "-"*60)
        
        start_time = time.time()
        
        self.history = self.model.fit(
            x_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.training_time = time.time() - start_time
        
        self._print_training_summary()
        self._save_training_info()
        
        return self.history
    
    def train_with_augmentation(self, train_generator, steps_per_epoch, 
                                x_val, y_val, epochs=None):
        """
        Train the model with data augmentation using a generator.
        
        Args:
            train_generator: Data generator for augmented training data
            steps_per_epoch: Number of batches per epoch
            x_val: Validation images
            y_val: Validation labels
            epochs: Number of epochs
            
        Returns:
            Training history
        """
        if epochs is None:
            epochs = EPOCHS
        
        print("\n" + "="*60)
        print("STARTING TRAINING (With Data Augmentation)")
        print("="*60)
        print(f"Epochs: {epochs}")
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Validation samples: {len(x_val)}")
        
        print("\nCallbacks:")
        callbacks = self._create_callbacks()
        
        print("\n" + "-"*60)
        
        start_time = time.time()
        
        self.history = self.model.fit(
            train_generator,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            validation_data=(x_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        self.training_time = time.time() - start_time
        
        self._print_training_summary()
        self._save_training_info()
        
        return self.history
    
    def _print_training_summary(self):
        """Print summary of training results."""
        print("\n" + "="*60)
        print("TRAINING COMPLETE")
        print("="*60)
        
        # Time
        hours = int(self.training_time // 3600)
        minutes = int((self.training_time % 3600) // 60)
        seconds = int(self.training_time % 60)
        print(f"Total training time: {hours:02d}:{minutes:02d}:{seconds:02d}")
        
        # Best metrics
        best_val_acc = max(self.history.history['val_accuracy'])
        best_epoch = self.history.history['val_accuracy'].index(best_val_acc) + 1
        final_train_acc = self.history.history['accuracy'][-1]
        final_val_acc = self.history.history['val_accuracy'][-1]
        
        print(f"\nBest validation accuracy: {best_val_acc:.4f} (Epoch {best_epoch})")
        print(f"Final training accuracy: {final_train_acc:.4f}")
        print(f"Final validation accuracy: {final_val_acc:.4f}")
        
        # Check for overfitting
        if final_train_acc - final_val_acc > 0.1:
            print("\n⚠️  Warning: Significant gap between train and val accuracy.")
            print("   Consider more regularization or data augmentation.")
        
        print("="*60 + "\n")
    
    def _save_training_info(self):
        """Save training information to JSON file."""
        info = {
            'experiment_name': self.experiment_name,
            'training_time_seconds': self.training_time,
            'epochs_trained': len(self.history.history['loss']),
            'best_val_accuracy': float(max(self.history.history['val_accuracy'])),
            'final_train_accuracy': float(self.history.history['accuracy'][-1]),
            'final_val_accuracy': float(self.history.history['val_accuracy'][-1]),
            'final_train_loss': float(self.history.history['loss'][-1]),
            'final_val_loss': float(self.history.history['val_loss'][-1]),
        }
        
        info_path = os.path.join(self.experiment_dir, 'training_info.json')
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        print(f"Training info saved to {info_path}")
    
    def save_final_model(self, filename='final_model.keras'):
        """
        Save the final trained model.
        
        Args:
            filename: Name for the saved model file
        """
        save_path = os.path.join(self.checkpoint_dir, filename)
        self.model.save(save_path)
        print(f"Final model saved to {save_path}")
        
        return save_path
    
    def get_best_model_path(self):
        """Get path to the best saved model."""
        return os.path.join(self.checkpoint_dir, 'best_model.keras')
    
    def load_best_model(self):
        """Load the best saved model."""
        best_path = self.get_best_model_path()
        if os.path.exists(best_path):
            self.model = tf.keras.models.load_model(best_path)
            print(f"Loaded best model from {best_path}")
            return self.model
        else:
            print(f"No saved model found at {best_path}")
            return None


def quick_train(model, data_loader, epochs=None, use_augmentation=True, 
                experiment_name=None):
    """
    Convenience function for quick training setup.
    
    Args:
        model: Keras model to train
        data_loader: CIFAR10DataLoader instance
        epochs: Number of epochs
        use_augmentation: Whether to use data augmentation
        experiment_name: Name for the experiment
        
    Returns:
        Trained model and history
    """
    trainer = CNNTrainer(model, experiment_name)
    trainer.compile_model()
    
    x_val, y_val = data_loader.get_val_data()
    
    if use_augmentation:
        generator = data_loader.create_augmented_generator()
        steps = data_loader.get_steps_per_epoch()
        history = trainer.train_with_augmentation(
            generator, steps, x_val, y_val, epochs
        )
    else:
        x_train, y_train = data_loader.get_train_data()
        history = trainer.train(x_train, y_train, x_val, y_val, epochs)
    
    trainer.save_final_model()
    
    return trainer.model, history, trainer


# For direct testing
if __name__ == "__main__":
    print("Training module loaded successfully.")
    print("Use CNNTrainer class or quick_train() function to train models.")
