#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIFAR-10 CNN Image Classification
Main script to run the complete training and evaluation pipeline.

This project implements a Convolutional Neural Network for classifying
images from the CIFAR-10 dataset into 10 categories.

Usage:
    python main.py                    # Full pipeline with augmentation
    python main.py --no-augmentation  # Train without augmentation
    python main.py --epochs 30        # Custom number of epochs
    python main.py --evaluate-only    # Only evaluate existing model

Author: [Your Name]
Date: [Date]
"""

import argparse
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# Import project modules
from config import (
    CLASS_NAMES, EPOCHS, OUTPUT_DIR, MODEL_DIR,
    USE_BATCH_NORM, USE_GLOBAL_AVG_POOL
)
from utils.helpers import (
    set_seeds, plot_sample_images, plot_training_history,
    plot_confusion_matrix, print_classification_report,
    visualize_filters, visualize_feature_maps,
    plot_misclassified_images, get_model_summary_stats
)
from data.data_loader import CIFAR10DataLoader, visualize_augmentation
from models.cnn_model import (
    build_standard_cnn, build_simple_cnn, build_deep_cnn,
    compare_architectures
)
from models.trainer import CNNTrainer, quick_train
from models.evaluator import CNNEvaluator


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='CIFAR-10 CNN Image Classification',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--epochs', type=int, default=EPOCHS,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--no-augmentation', action='store_true',
        help='Train without data augmentation'
    )
    parser.add_argument(
        '--model', type=str, default='standard',
        choices=['simple', 'standard', 'deep'],
        help='Model architecture to use'
    )
    parser.add_argument(
        '--evaluate-only', action='store_true',
        help='Skip training and only evaluate existing model'
    )
    parser.add_argument(
        '--model-path', type=str, default=None,
        help='Path to existing model for evaluation'
    )
    parser.add_argument(
        '--experiment-name', type=str, default=None,
        help='Name for this experiment'
    )
    parser.add_argument(
        '--skip-visualizations', action='store_true',
        help='Skip generating visualizations'
    )
    parser.add_argument(
        '--compare-models', action='store_true',
        help='Compare different model architectures'
    )
    
    return parser.parse_args()


def print_header():
    """Print project header."""
    print("\n" + "="*70)
    print(" "*15 + "CIFAR-10 CNN IMAGE CLASSIFICATION")
    print("="*70)
    print("""
    This project implements a Convolutional Neural Network to classify
    images from the CIFAR-10 dataset into 10 categories:
    
    airplane | automobile | bird | cat  | deer
    dog      | frog       | horse| ship | truck
    """)
    print("="*70 + "\n")


def main():
    """Main execution function."""
    args = parse_arguments()
    
    # Print header
    print_header()
    
    # Set random seeds for reproducibility
    set_seeds()
    
    # Compare architectures if requested
    if args.compare_models:
        compare_architectures()
        return
    
    # =========================================================================
    # STEP 1: Load and Prepare Data
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 1: LOADING AND PREPARING DATA")
    print("="*70)
    
    data_loader = CIFAR10DataLoader()
    data_loader.load_data()
    
    x_train, y_train = data_loader.get_train_data()
    x_val, y_val = data_loader.get_val_data()
    x_test, y_test = data_loader.get_test_data()
    
    # Visualize sample images
    if not args.skip_visualizations:
        print("\nDisplaying sample images from the dataset...")
        plot_sample_images(
            x_train, y_train, CLASS_NAMES,
            save_path=os.path.join(OUTPUT_DIR, 'sample_images.png')
        )
        
        if not args.no_augmentation:
            print("\nDisplaying augmentation examples...")
            visualize_augmentation(data_loader)
    
    # =========================================================================
    # STEP 2: Build Model
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 2: BUILDING MODEL")
    print("="*70)
    
    # Select model architecture
    if args.model == 'simple':
        model = build_simple_cnn()
    elif args.model == 'deep':
        model = build_deep_cnn()
    else:
        model = build_standard_cnn()
    
    # Print model summary and statistics
    print("\nModel Architecture:")
    model.summary()
    get_model_summary_stats(model)
    
    # =========================================================================
    # STEP 3: Train Model (or load existing)
    # =========================================================================
    if not args.evaluate_only:
        print("\n" + "="*70)
        print("STEP 3: TRAINING MODEL")
        print("="*70)
        
        # Set up trainer
        trainer = CNNTrainer(model, experiment_name=args.experiment_name)
        trainer.compile_model()
        
        # Train with or without augmentation
        if args.no_augmentation:
            print("\nTraining WITHOUT data augmentation...")
            history = trainer.train(
                x_train, y_train,
                x_val, y_val,
                epochs=args.epochs
            )
        else:
            print("\nTraining WITH data augmentation...")
            train_generator = data_loader.create_augmented_generator()
            steps_per_epoch = data_loader.get_steps_per_epoch()
            
            history = trainer.train_with_augmentation(
                train_generator,
                steps_per_epoch,
                x_val, y_val,
                epochs=args.epochs
            )
        
        # Save final model
        model_save_path = trainer.save_final_model()
        
        # Plot training history
        if not args.skip_visualizations:
            print("\nGenerating training plots...")
            plot_training_history(
                history,
                save_path=os.path.join(trainer.experiment_dir, 'training_history.png')
            )
        
        # Use trained model for evaluation
        model = trainer.model
        experiment_dir = trainer.experiment_dir
        
    else:
        # Load existing model
        if args.model_path:
            model_path = args.model_path
        else:
            # Try to find most recent model
            model_path = os.path.join(MODEL_DIR, 'best_model.keras')
        
        print(f"\nLoading existing model from: {model_path}")
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        experiment_dir = OUTPUT_DIR
    
    # =========================================================================
    # STEP 4: Evaluate Model
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 4: EVALUATING MODEL")
    print("="*70)
    
    evaluator = CNNEvaluator(model, experiment_name=args.experiment_name)
    results = evaluator.evaluate(x_test, y_test)
    
    # Confidence analysis
    evaluator.analyze_confidence_distribution(x_test, y_test)
    
    # Print classification report
    predictions = evaluator.predictions
    print_classification_report(y_test, predictions, CLASS_NAMES)
    
    # =========================================================================
    # STEP 5: Generate Visualizations
    # =========================================================================
    if not args.skip_visualizations:
        print("\n" + "="*70)
        print("STEP 5: GENERATING VISUALIZATIONS")
        print("="*70)
        
        # Confusion matrix
        print("\nGenerating confusion matrix...")
        plot_confusion_matrix(
            y_test, predictions, CLASS_NAMES,
            save_path=os.path.join(experiment_dir, 'confusion_matrix.png')
        )
        
        # Misclassified images
        print("\nAnalyzing misclassified images...")
        plot_misclassified_images(
            x_test, y_test, predictions, CLASS_NAMES,
            save_path=os.path.join(experiment_dir, 'misclassified_images.png')
        )
        
        # Filter visualization
        print("\nVisualizing learned filters...")
        visualize_filters(
            model, layer_index=0,
            save_path=os.path.join(experiment_dir, 'filters_layer1.png')
        )
        
        # Feature map visualization
        print("\nVisualizing feature maps...")
        sample_image = x_test[0]
        visualize_feature_maps(
            model, sample_image,
            save_path=os.path.join(experiment_dir, 'feature_maps.png')
        )
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"""
    Final Test Accuracy: {results['test_accuracy']*100:.2f}%
    
    Model saved to: {MODEL_DIR}
    Results saved to: {experiment_dir}
    
    Files generated:
    - training_history.png (loss and accuracy curves)
    - confusion_matrix.png (classification confusion matrix)
    - misclassified_images.png (examples of errors)
    - filters_layer1.png (learned first-layer filters)
    - feature_maps.png (network activations)
    - evaluation_results.json (detailed metrics)
    - training_log.csv (epoch-by-epoch training log)
    """)
    print("="*70 + "\n")
    
    return results


if __name__ == "__main__":
    main()
