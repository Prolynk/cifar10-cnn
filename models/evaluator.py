# -*- coding: utf-8 -*-
"""
Evaluation module for CIFAR-10 CNN.
Handles model evaluation, prediction, and comprehensive analysis.
"""

import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support, accuracy_score
)

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CLASS_NAMES, OUTPUT_DIR


class CNNEvaluator:
    """
    Comprehensive evaluation of trained CNN models.
    """
    
    def __init__(self, model, experiment_name=None):
        """
        Initialize evaluator.
        
        Args:
            model: Trained Keras model
            experiment_name: Name of the experiment for saving results
        """
        self.model = model
        self.experiment_name = experiment_name or "evaluation"
        
        self.results = {}
        self.predictions = None
        self.pred_classes = None
        
        # Create output directory
        self.output_dir = os.path.join(OUTPUT_DIR, self.experiment_name)
        os.makedirs(self.output_dir, exist_ok=True)
    
    def evaluate(self, x_test, y_test, verbose=1):
        """
        Run full evaluation on test data.
        
        Args:
            x_test: Test images
            y_test: Test labels (one-hot encoded)
            verbose: Verbosity level
            
        Returns:
            Dictionary with evaluation results
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Get predictions
        print("\nGenerating predictions...")
        self.predictions = self.model.predict(x_test, verbose=verbose)
        self.pred_classes = np.argmax(self.predictions, axis=1)
        
        # Convert true labels from one-hot if necessary
        if len(y_test.shape) > 1:
            true_classes = np.argmax(y_test, axis=1)
        else:
            true_classes = y_test
        
        # Basic metrics
        print("\nCalculating metrics...")
        test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            true_classes, self.pred_classes, average=None
        )
        
        # Macro and weighted averages
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            true_classes, self.pred_classes, average='macro'
        )
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            true_classes, self.pred_classes, average='weighted'
        )
        
        # Store results
        self.results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_accuracy),
            'macro_precision': float(macro_precision),
            'macro_recall': float(macro_recall),
            'macro_f1': float(macro_f1),
            'weighted_precision': float(weighted_precision),
            'weighted_recall': float(weighted_recall),
            'weighted_f1': float(weighted_f1),
            'per_class': {}
        }
        
        # Per-class results
        for i, class_name in enumerate(CLASS_NAMES):
            self.results['per_class'][class_name] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'support': int(support[i])
            }
        
        # Confusion matrix
        self.results['confusion_matrix'] = confusion_matrix(
            true_classes, self.pred_classes
        ).tolist()
        
        # Print summary
        self._print_evaluation_summary(true_classes)
        
        # Save results
        self._save_results()
        
        return self.results
    
    def _print_evaluation_summary(self, true_classes):
        """Print formatted evaluation summary."""
        print("\n" + "-"*60)
        print("OVERALL METRICS")
        print("-"*60)
        print(f"Test Loss:     {self.results['test_loss']:.4f}")
        print(f"Test Accuracy: {self.results['test_accuracy']:.4f} "
              f"({self.results['test_accuracy']*100:.2f}%)")
        print(f"\nMacro F1:      {self.results['macro_f1']:.4f}")
        print(f"Weighted F1:   {self.results['weighted_f1']:.4f}")
        
        print("\n" + "-"*60)
        print("PER-CLASS PERFORMANCE")
        print("-"*60)
        print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
        print("-"*60)
        
        for class_name in CLASS_NAMES:
            metrics = self.results['per_class'][class_name]
            print(f"{class_name:<12} {metrics['precision']:>10.4f} "
                  f"{metrics['recall']:>10.4f} {metrics['f1_score']:>10.4f} "
                  f"{metrics['support']:>10}")
        
        print("-"*60)
        
        # Most confused classes
        print("\n" + "-"*60)
        print("MOST CONFUSED CLASS PAIRS")
        print("-"*60)
        
        cm = np.array(self.results['confusion_matrix'])
        np.fill_diagonal(cm, 0)  # Zero out diagonal
        
        # Find top 5 confusions
        flat_indices = np.argsort(cm.flatten())[::-1][:5]
        
        for idx in flat_indices:
            true_idx = idx // len(CLASS_NAMES)
            pred_idx = idx % len(CLASS_NAMES)
            count = cm[true_idx, pred_idx]
            if count > 0:
                print(f"  {CLASS_NAMES[true_idx]} → {CLASS_NAMES[pred_idx]}: "
                      f"{count} misclassifications")
        
        print("="*60 + "\n")
    
    def _save_results(self):
        """Save evaluation results to JSON."""
        results_path = os.path.join(self.output_dir, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to {results_path}")
    
    def predict_single_image(self, image, top_k=5):
        """
        Predict class for a single image with confidence scores.
        
        Args:
            image: Single image array (32, 32, 3)
            top_k: Number of top predictions to return
            
        Returns:
            List of (class_name, probability) tuples
        """
        # Ensure correct shape
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Normalize if needed
        if image.max() > 1.0:
            image = image.astype('float32') / 255.0
        
        # Get predictions
        predictions = self.model.predict(image, verbose=0)[0]
        
        # Get top-k predictions
        top_indices = np.argsort(predictions)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                'class': CLASS_NAMES[idx],
                'probability': float(predictions[idx]),
                'percentage': f"{predictions[idx]*100:.2f}%"
            })
        
        return results
    
    def get_misclassified_samples(self, x_test, y_test, max_samples=100):
        """
        Get indices and details of misclassified samples.
        
        Args:
            x_test: Test images
            y_test: Test labels
            max_samples: Maximum number of misclassified samples to return
            
        Returns:
            Dictionary with misclassified sample info
        """
        if self.pred_classes is None:
            self.predictions = self.model.predict(x_test, verbose=0)
            self.pred_classes = np.argmax(self.predictions, axis=1)
        
        # Convert true labels
        if len(y_test.shape) > 1:
            true_classes = np.argmax(y_test, axis=1)
        else:
            true_classes = y_test
        
        # Find misclassified
        misclassified_mask = self.pred_classes != true_classes
        misclassified_indices = np.where(misclassified_mask)[0]
        
        # Limit samples
        if len(misclassified_indices) > max_samples:
            misclassified_indices = np.random.choice(
                misclassified_indices, max_samples, replace=False
            )
        
        misclassified_samples = []
        for idx in misclassified_indices:
            misclassified_samples.append({
                'index': int(idx),
                'true_class': CLASS_NAMES[true_classes[idx]],
                'predicted_class': CLASS_NAMES[self.pred_classes[idx]],
                'confidence': float(self.predictions[idx, self.pred_classes[idx]])
            })
        
        return {
            'total_misclassified': int(misclassified_mask.sum()),
            'samples': misclassified_samples
        }
    
    def analyze_confidence_distribution(self, x_test, y_test):
        """
        Analyze prediction confidence for correct vs incorrect predictions.
        
        Args:
            x_test: Test images
            y_test: Test labels
            
        Returns:
            Dictionary with confidence analysis
        """
        if self.predictions is None:
            self.predictions = self.model.predict(x_test, verbose=0)
            self.pred_classes = np.argmax(self.predictions, axis=1)
        
        # Convert true labels
        if len(y_test.shape) > 1:
            true_classes = np.argmax(y_test, axis=1)
        else:
            true_classes = y_test
        
        # Get max confidence for each prediction
        max_confidences = np.max(self.predictions, axis=1)
        
        # Separate correct and incorrect
        correct_mask = self.pred_classes == true_classes
        
        correct_confidences = max_confidences[correct_mask]
        incorrect_confidences = max_confidences[~correct_mask]
        
        analysis = {
            'correct_predictions': {
                'count': int(correct_mask.sum()),
                'mean_confidence': float(correct_confidences.mean()),
                'std_confidence': float(correct_confidences.std()),
                'min_confidence': float(correct_confidences.min()),
                'max_confidence': float(correct_confidences.max())
            },
            'incorrect_predictions': {
                'count': int((~correct_mask).sum()),
                'mean_confidence': float(incorrect_confidences.mean()) if len(incorrect_confidences) > 0 else 0,
                'std_confidence': float(incorrect_confidences.std()) if len(incorrect_confidences) > 0 else 0,
                'min_confidence': float(incorrect_confidences.min()) if len(incorrect_confidences) > 0 else 0,
                'max_confidence': float(incorrect_confidences.max()) if len(incorrect_confidences) > 0 else 0
            }
        }
        
        print("\n" + "-"*60)
        print("CONFIDENCE ANALYSIS")
        print("-"*60)
        print(f"Correct predictions ({analysis['correct_predictions']['count']}):")
        print(f"  Mean confidence: {analysis['correct_predictions']['mean_confidence']:.4f}")
        print(f"  Std confidence:  {analysis['correct_predictions']['std_confidence']:.4f}")
        
        print(f"\nIncorrect predictions ({analysis['incorrect_predictions']['count']}):")
        print(f"  Mean confidence: {analysis['incorrect_predictions']['mean_confidence']:.4f}")
        print(f"  Std confidence:  {analysis['incorrect_predictions']['std_confidence']:.4f}")
        print("-"*60 + "\n")
        
        return analysis


def load_and_evaluate(model_path, x_test, y_test, experiment_name=None):
    """
    Convenience function to load a model and evaluate it.
    
    Args:
        model_path: Path to saved model
        x_test: Test images
        y_test: Test labels
        experiment_name: Name for saving results
        
    Returns:
        Evaluation results
    """
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    evaluator = CNNEvaluator(model, experiment_name)
    results = evaluator.evaluate(x_test, y_test)
    
    return results, evaluator


# For direct testing
if __name__ == "__main__":
    print("Evaluation module loaded successfully.")
    print("Use CNNEvaluator class or load_and_evaluate() function.")
