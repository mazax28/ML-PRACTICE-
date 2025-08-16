#!/usr/bin/env python3
"""
MNIST CNN Training Script

This script trains a simple Convolutional Neural Network on the MNIST dataset
using TensorFlow/Keras and configuration from config.yaml.

Usage:
    python train.py
    python train.py --config custom_config.yaml
"""

import os
import sys
import yaml
import argparse
import logging
import numpy as np
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import to_categorical

# Import shared utilities
from shared.preprocessing import get_data_info
from shared.visualization import (
    plot_confusion_matrix, plot_training_history
)


def setup_logging(config):
    """Setup logging configuration."""
    log_level = getattr(logging, config['logging']['level'])
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    
    if config['logging']['log_to_file']:
        # Create log directory
        log_dir = Path(__file__).parent.parent / Path(config['logging']['log_file_path']).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            level=log_level,
            format=log_format,
            handlers=[
                logging.FileHandler(Path(__file__).parent.parent / config['logging']['log_file_path']),
                logging.StreamHandler()
            ]
        )
    else:
        logging.basicConfig(level=log_level, format=log_format)
    
    return logging.getLogger(__name__)


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def setup_gpu(config):
    """Setup GPU configuration."""
    if config['hardware']['use_gpu']:
        # Check if GPU is available
        if len(tf.config.list_physical_devices('GPU')) > 0:
            logger = logging.getLogger(__name__)
            logger.info("GPU detected and will be used for training")
            
            # Enable mixed precision if specified
            if config['hardware']['mixed_precision']:
                policy = tf.keras.mixed_precision.Policy('mixed_float16')
                tf.keras.mixed_precision.set_global_policy(policy)
                logger.info("Mixed precision enabled")
        else:
            logging.getLogger(__name__).warning("GPU requested but not available. Using CPU.")
    else:
        # Force CPU usage
        tf.config.set_visible_devices([], 'GPU')
        logging.getLogger(__name__).info("Using CPU for training")


def create_output_directories(config):
    """Create output directories if they don't exist."""
    if config['output']['create_directories']:
        base_path = Path(__file__).parent.parent
        
        for dir_type in ['model_save_path', 'plots_save_path', 'results_save_path', 'logs_save_path']:
            dir_path = base_path / config['output'][dir_type]
            dir_path.mkdir(parents=True, exist_ok=True)


def load_data(config):
    """Load and return the MNIST dataset."""
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    
    logger = logging.getLogger(__name__)
    logger.info(f"MNIST dataset loaded: Train={X_train.shape}, Test={X_test.shape}")
    
    return X_train, y_train, X_test, y_test


def preprocess_data(X_train, y_train, X_test, y_test, config):
    """Preprocess the data according to configuration."""
    logger = logging.getLogger(__name__)
    
    # Normalize pixel values
    if config['preprocessing']['normalize']:
        norm_range = config['preprocessing']['normalization_range']
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        if norm_range != [0, 1]:
            # Scale to custom range
            X_train = X_train * (norm_range[1] - norm_range[0]) + norm_range[0]
            X_test = X_test * (norm_range[1] - norm_range[0]) + norm_range[0]
        
        logger.info(f"Pixel values normalized to range {norm_range}")
    
    # Reshape for CNN
    if config['preprocessing']['reshape_input']:
        target_shape = config['preprocessing']['target_shape']
        X_train = X_train.reshape(X_train.shape[0], *target_shape)
        X_test = X_test.reshape(X_test.shape[0], *target_shape)
        logger.info(f"Images reshaped to {target_shape}")
    
    # One-hot encode labels
    if config['preprocessing']['one_hot_encode']:
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)
        logger.info("Labels one-hot encoded")
    
    # Split training data for validation
    if config['dataset']['validation_split'] > 0:
        val_split = config['dataset']['validation_split']
        split_idx = int(len(X_train) * (1 - val_split))
        
        X_val = X_train[split_idx:]
        y_val = y_train[split_idx:]
        X_train = X_train[:split_idx]
        y_train = y_train[:split_idx]
        
        logger.info(f"Validation split: {len(X_val)} samples")
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    return X_train, None, X_test, y_train, None, y_test


def create_model(config):
    """Create and compile the CNN model."""
    logger = logging.getLogger(__name__)
    
    # Input shape from config
    input_shape = config['preprocessing']['target_shape']
    
    # Build model
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))
    
    # Add convolutional layers
    for i, conv_config in enumerate(config['model']['architecture']['conv_layers']):
        model.add(layers.Conv2D(
            filters=conv_config['filters'],
            kernel_size=conv_config['kernel_size'],
            activation=conv_config['activation'],
            name=f'conv2d_{i+1}'
        ))
        model.add(layers.MaxPooling2D((2, 2), name=f'maxpool_{i+1}'))
    
    # Flatten for dense layers
    model.add(layers.Flatten())
    
    # Add dense layers
    for i, dense_config in enumerate(config['model']['architecture']['dense_layers']):
        model.add(layers.Dense(
            units=dense_config['units'],
            activation=dense_config['activation'],
            name=f'dense_{i+1}'
        ))
        
        # Add dropout if specified
        if 'dropout_rate' in dense_config and dense_config['dropout_rate'] > 0:
            model.add(layers.Dropout(dense_config['dropout_rate'], name=f'dropout_{i+1}'))
    
    # Output layer
    model.add(layers.Dense(
        units=config['model']['architecture']['output_units'],
        activation=config['model']['architecture']['output_activation'],
        name='output'
    ))
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config['training']['learning_rate']),
        loss=config['training']['loss_function'],
        metrics=config['training']['metrics']
    )
    
    logger.info("Model created and compiled")
    logger.info(f"Model has {model.count_params()} trainable parameters")
    
    return model


def setup_callbacks(config):
    """Setup training callbacks."""
    callback_list = []
    
    # Early stopping
    if 'early_stopping' in config['training']:
        es_config = config['training']['early_stopping']
        callback_list.append(
            callbacks.EarlyStopping(
                monitor=es_config['monitor'],
                patience=es_config['patience'],
                restore_best_weights=es_config['restore_best_weights'],
                verbose=1
            )
        )
    
    # Reduce learning rate on plateau
    if 'reduce_lr_on_plateau' in config['training']:
        rlr_config = config['training']['reduce_lr_on_plateau']
        callback_list.append(
            callbacks.ReduceLROnPlateau(
                monitor=rlr_config['monitor'],
                factor=rlr_config['factor'],
                patience=rlr_config['patience'],
                min_lr=rlr_config['min_lr'],
                verbose=1
            )
        )
    
    # Model checkpoint (save best model)
    if config['training']['save_model'] and config['training']['save_best_only']:
        model_path = Path(__file__).parent.parent / config['output']['model_save_path']
        callback_list.append(
            callbacks.ModelCheckpoint(
                filepath=model_path / 'best_model.h5',
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        )
    
    return callback_list


def train_model(model, X_train, y_train, X_val, y_val, config):
    """Train the model."""
    logger = logging.getLogger(__name__)
    
    # Setup callbacks
    callback_list = setup_callbacks(config)
    
    # Train model
    logger.info("Starting model training...")
    history = model.fit(
        X_train, y_train,
        batch_size=config['training']['batch_size'],
        epochs=config['training']['epochs'],
        validation_data=(X_val, y_val) if X_val is not None else None,
        callbacks=callback_list,
        verbose=1
    )
    
    logger.info("Model training completed")
    return history


def evaluate_model(model, X_test, y_test, config):
    """Evaluate the model."""
    logger = logging.getLogger(__name__)
    
    # Evaluate model
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Make predictions
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test
    
    # Calculate additional metrics
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    metrics = {
        'test_loss': test_loss,
        'test_accuracy': test_accuracy,
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1': f1_score(y_true, y_pred, average='weighted')
    }
    
    return y_pred, y_pred_prob, metrics


def create_visualizations(model, history, X_test, y_test, y_pred, config):
    """Create and save visualizations."""
    base_path = Path(__file__).parent.parent
    plots_dir = base_path / config['output']['plots_save_path']
    
    # Plot training history
    if config['evaluation']['plot_training_history']:
        plot_training_history(
            history.history,
            metrics=['loss', 'accuracy'],
            save_path=plots_dir / "training_history.png"
        )
    
    # Plot confusion matrix
    if config['evaluation']['plot_confusion_matrix']:
        y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test
        class_names = [str(i) for i in range(10)]
        plot_confusion_matrix(
            y_true, y_pred,
            class_names=class_names,
            title="MNIST CNN - Confusion Matrix",
            save_path=plots_dir / "confusion_matrix.png"
        )
    
    # Plot sample predictions
    if config['evaluation']['plot_sample_predictions']:
        plot_sample_predictions(X_test, y_test, y_pred, config, plots_dir)


def plot_sample_predictions(X_test, y_test, y_pred, config, plots_dir):
    """Plot sample predictions with images."""
    import matplotlib.pyplot as plt
    
    n_samples = config['evaluation']['num_sample_predictions']
    y_true = np.argmax(y_test, axis=1) if y_test.ndim > 1 else y_test
    
    # Select random samples
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()
    
    for i, idx in enumerate(indices):
        # Display image
        axes[i].imshow(X_test[idx].squeeze(), cmap='gray')
        
        # Add prediction info
        true_label = y_true[idx]
        pred_label = y_pred[idx]
        color = 'green' if true_label == pred_label else 'red'
        
        axes[i].set_title(f'True: {true_label}, Pred: {pred_label}', color=color)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(plots_dir / "sample_predictions.png", dpi=300, bbox_inches='tight')
    plt.show()


def save_results(model, history, metrics, config):
    """Save model and results."""
    base_path = Path(__file__).parent.parent
    
    # Save model
    if config['training']['save_model']:
        model_dir = base_path / config['output']['model_save_path']
        if not config['training']['save_best_only']:  # Save final model if not already saved
            model.save(model_dir / 'final_model.h5')
        
        # Save model architecture
        with open(model_dir / 'model_architecture.json', 'w') as f:
            f.write(model.to_json())
        
        print(f"Model saved to {model_dir}")
    
    # Save results
    results_dir = base_path / config['output']['results_save_path']
    results = {
        'model_config': config['model'],
        'training_config': config['training'],
        'final_metrics': metrics,
        'training_history': {
            'loss': [float(x) for x in history.history['loss']],
            'accuracy': [float(x) for x in history.history['accuracy']],
        },
        'config': config
    }
    
    # Add validation history if available
    if 'val_loss' in history.history:
        results['training_history']['val_loss'] = [float(x) for x in history.history['val_loss']]
        results['training_history']['val_accuracy'] = [float(x) for x in history.history['val_accuracy']]
    
    # Save as YAML
    with open(results_dir / "results.yaml", 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"Results saved to {results_dir}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train MNIST CNN')
    parser.add_argument('--config', default='config.yaml', 
                       help='Path to configuration file')
    args = parser.parse_args()
    
    # Load configuration
    config_path = Path(__file__).parent.parent / args.config
    config = load_config(config_path)
    
    # Setup logging
    logger = setup_logging(config)
    logger.info("Starting MNIST CNN training")
    
    # Setup GPU
    setup_gpu(config)
    
    # Create output directories
    create_output_directories(config)
    
    # Load data
    logger.info("Loading MNIST dataset...")
    X_train, y_train, X_test, y_test = load_data(config)
    
    # Preprocess data
    logger.info("Preprocessing data...")
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(
        X_train, y_train, X_test, y_test, config
    )
    
    # Create model
    logger.info("Creating CNN model...")
    model = create_model(config)
    
    # Print model summary
    print("\nModel Architecture:")
    model.summary()
    
    # Train model
    logger.info("Training model...")
    history = train_model(model, X_train, y_train, X_val, y_val, config)
    
    # Evaluate model
    logger.info("Evaluating model...")
    y_pred, y_pred_prob, metrics = evaluate_model(model, X_test, y_test, config)
    
    # Create visualizations
    logger.info("Creating visualizations...")
    create_visualizations(model, history, X_test, y_test, y_pred, config)
    
    # Save results
    logger.info("Saving results...")
    save_results(model, history, metrics, config)
    
    logger.info("Training completed successfully!")
    
    # Print final summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    print(f"Final Test Accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Final Test Loss: {metrics['test_loss']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1']:.4f}")
    print(f"Total Epochs: {len(history.history['loss'])}")
    print(f"Results saved to: {Path(__file__).parent.parent / config['output']['results_save_path']}")


if __name__ == "__main__":
    main()
