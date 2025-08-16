#!/usr/bin/env python3
"""
Iris Classifier Training Script

This script trains a decision tree classifier on the Iris dataset using
configuration from config.yaml and shared utilities from the monorepo.

Usage:
    python train.py
    python train.py --config custom_config.yaml
"""

import os
import sys
import yaml
import joblib
import argparse
import logging
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report

# Import shared utilities
from shared.preprocessing import split_data, normalize_features, get_data_info
from shared.visualization import (
    plot_confusion_matrix, plot_feature_importance, 
    plot_roc_curve, plot_data_distribution
)


def setup_logging(level="INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def create_output_directories(config):
    """Create output directories if they don't exist."""
    if config['output']['create_directories']:
        base_path = Path(__file__).parent.parent
        
        for dir_type in ['model_save_path', 'plots_save_path', 'results_save_path']:
            dir_path = base_path / config['output'][dir_type]
            dir_path.mkdir(parents=True, exist_ok=True)


def load_data(config):
    """Load and return the Iris dataset."""
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def get_model(config):
    """Initialize and return the model based on configuration."""
    model_type = config['model']['type']
    hyperparams = config['model']['hyperparameters']
    
    if model_type == "DecisionTreeClassifier":
        return DecisionTreeClassifier(**hyperparams)
    elif model_type == "RandomForestClassifier":
        return RandomForestClassifier(**hyperparams)
    elif model_type == "LogisticRegression":
        return LogisticRegression(**hyperparams)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def preprocess_data(X, y, config):
    """Preprocess the data according to configuration."""
    logger = logging.getLogger(__name__)
    
    # Split data
    if config['dataset']['validation_size']:
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(
            X, y,
            test_size=config['dataset']['test_size'],
            val_size=config['dataset']['validation_size'],
            random_state=config['dataset']['random_state'],
            stratify=config['dataset']['stratify']
        )
    else:
        X_train, X_test, y_train, y_test = split_data(
            X, y,
            test_size=config['dataset']['test_size'],
            random_state=config['dataset']['random_state'],
            stratify=config['dataset']['stratify']
        )
        X_val, y_val = None, None
    
    # Normalize features if specified
    scaler = None
    if config['preprocessing']['normalize_features']:
        X_train, X_test, X_val, scaler = normalize_features(
            X_train, X_test, X_val,
            method=config['preprocessing']['normalization_method']
        )
        logger.info("Features normalized")
    
    return X_train, X_test, X_val, y_train, y_test, y_val, scaler


def train_model(model, X_train, y_train, config):
    """Train the model and perform cross-validation."""
    logger = logging.getLogger(__name__)
    
    # Perform cross-validation
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=config['training']['cross_validation_folds'],
        scoring=config['training']['scoring_metric']
    )
    
    logger.info(f"Cross-validation scores: {cv_scores}")
    logger.info(f"CV mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Train final model on full training set
    model.fit(X_train, y_train)
    logger.info("Model training completed")
    
    return model, cv_scores


def evaluate_model(model, X_test, y_test, target_names, config):
    """Evaluate the model and return metrics."""
    logger = logging.getLogger(__name__)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    metrics = {}
    for metric_name in config['evaluation']['metrics']:
        if metric_name == 'accuracy':
            metrics[metric_name] = accuracy_score(y_test, y_pred)
        elif metric_name == 'precision':
            metrics[metric_name] = precision_score(y_test, y_pred, average='weighted')
        elif metric_name == 'recall':
            metrics[metric_name] = recall_score(y_test, y_pred, average='weighted')
        elif metric_name == 'f1':
            metrics[metric_name] = f1_score(y_test, y_pred, average='weighted')
    
    # Log metrics
    logger.info("Model Evaluation Results:")
    for metric_name, score in metrics.items():
        logger.info(f"{metric_name.title()}: {score:.4f}")
    
    # Print detailed classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    return y_pred, y_prob, metrics


def create_visualizations(model, X_test, y_test, y_pred, y_prob, feature_names, target_names, config):
    """Create and save visualizations."""
    base_path = Path(__file__).parent.parent
    plots_dir = base_path / config['output']['plots_save_path']
    
    # Plot confusion matrix
    if config['evaluation']['plot_confusion_matrix']:
        plot_confusion_matrix(
            y_test, y_pred, 
            class_names=target_names,
            title="Iris Classification - Confusion Matrix",
            save_path=plots_dir / "confusion_matrix.png"
        )
    
    # Plot feature importance (if available)
    if config['evaluation']['plot_feature_importance'] and hasattr(model, 'feature_importances_'):
        plot_feature_importance(
            model.feature_importances_,
            feature_names=feature_names,
            title="Feature Importance - Iris Classifier",
            save_path=plots_dir / "feature_importance.png"
        )
    
    # Plot ROC curve (if probabilities available)
    if config['evaluation']['plot_roc_curve'] and y_prob is not None:
        plot_roc_curve(
            y_test, y_prob,
            class_names=target_names,
            title="ROC Curve - Iris Classifier",
            save_path=plots_dir / "roc_curve.png"
        )


def save_results(model, scaler, metrics, cv_scores, config):
    """Save model, scaler, and results."""
    base_path = Path(__file__).parent.parent
    
    # Save model
    if config['training']['save_model']:
        model_dir = base_path / config['output']['model_save_path']
        joblib.dump(model, model_dir / "iris_classifier.pkl")
        
        if scaler:
            joblib.dump(scaler, model_dir / "scaler.pkl")
        
        print(f"Model saved to {model_dir}")
    
    # Save results
    results_dir = base_path / config['output']['results_save_path']
    results = {
        'model_type': config['model']['type'],
        'hyperparameters': config['model']['hyperparameters'],
        'cross_validation_scores': cv_scores.tolist(),
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'test_metrics': metrics,
        'config': config
    }
    
    # Save as YAML
    with open(results_dir / "results.yaml", 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"Results saved to {results_dir}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Iris Classifier')
    parser.add_argument('--config', default='config.yaml', 
                       help='Path to configuration file')
    args = parser.parse_args()
    
    # Load configuration
    config_path = Path(__file__).parent.parent / args.config
    config = load_config(config_path)
    
    # Setup logging
    logger = setup_logging(config['logging']['level'])
    logger.info("Starting Iris Classifier training")
    
    # Create output directories
    create_output_directories(config)
    
    # Load data
    logger.info("Loading dataset")
    X, y, feature_names, target_names = load_data(config)
    
    # Print dataset info
    data_info = get_data_info(X, y)
    logger.info(f"Dataset info: {data_info}")
    
    # Preprocess data
    logger.info("Preprocessing data")
    X_train, X_test, X_val, y_train, y_test, y_val, scaler = preprocess_data(X, y, config)
    
    # Initialize model
    logger.info(f"Initializing {config['model']['type']} model")
    model = get_model(config)
    
    # Train model
    logger.info("Training model")
    model, cv_scores = train_model(model, X_train, y_train, config)
    
    # Evaluate model
    logger.info("Evaluating model")
    y_pred, y_prob, metrics = evaluate_model(model, X_test, y_test, target_names, config)
    
    # Create visualizations
    logger.info("Creating visualizations")
    create_visualizations(model, X_test, y_test, y_pred, y_prob, 
                         feature_names, target_names, config)
    
    # Save results
    logger.info("Saving results")
    save_results(model, scaler, metrics, cv_scores, config)
    
    logger.info("Training completed successfully!")
    
    # Print final summary
    print(f"\n{'='*50}")
    print("TRAINING SUMMARY")
    print(f"{'='*50}")
    print(f"Model: {config['model']['type']}")
    print(f"Cross-validation score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"Test accuracy: {metrics.get('accuracy', 'N/A'):.4f}")
    print(f"Results saved to: {Path(__file__).parent.parent / config['output']['results_save_path']}")


if __name__ == "__main__":
    main()
