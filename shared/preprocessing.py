"""
Shared preprocessing utilities for Machine Learning projects.

This module contains common preprocessing functions that can be reused
across different ML models in the monorepo.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.utils import shuffle
from typing import Tuple, Optional, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def split_data(
    X: Union[np.ndarray, pd.DataFrame], 
    y: Union[np.ndarray, pd.Series],
    test_size: float = 0.2,
    val_size: Optional[float] = None,
    random_state: int = 42,
    stratify: bool = True
) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
           Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Split data into train/test or train/validation/test sets.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of data for test set (default: 0.2)
        val_size: Proportion of data for validation set (default: None)
        random_state: Random seed for reproducibility (default: 42)
        stratify: Whether to stratify split based on target distribution (default: True)
    
    Returns:
        If val_size is None: X_train, X_test, y_train, y_test
        If val_size is provided: X_train, X_val, X_test, y_train, y_val, y_test
    """
    stratify_param = y if stratify else None
    
    if val_size is None:
        # Simple train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_param
        )
        logger.info(f"Data split: Train={len(X_train)}, Test={len(X_test)}")
        return X_train, X_test, y_train, y_test
    else:
        # Train/val/test split
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(test_size + val_size), random_state=random_state, stratify=stratify_param
        )
        
        # Split temp into val and test
        test_ratio = test_size / (test_size + val_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=test_ratio, random_state=random_state,
            stratify=y_temp if stratify else None
        )
        
        logger.info(f"Data split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test


def normalize_features(
    X_train: Union[np.ndarray, pd.DataFrame],
    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    X_val: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    method: str = 'standard'
) -> Tuple[Union[np.ndarray, pd.DataFrame], Optional[Union[np.ndarray, pd.DataFrame]], 
           Optional[Union[np.ndarray, pd.DataFrame]], Union[StandardScaler, MinMaxScaler]]:
    """
    Normalize features using StandardScaler or MinMaxScaler.
    
    Args:
        X_train: Training features
        X_test: Test features (optional)
        X_val: Validation features (optional)
        method: 'standard' for StandardScaler, 'minmax' for MinMaxScaler
    
    Returns:
        Normalized X_train, X_test, X_val, and fitted scaler
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError("method must be 'standard' or 'minmax'")
    
    # Fit scaler on training data
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Transform test and validation data if provided
    X_test_scaled = scaler.transform(X_test) if X_test is not None else None
    X_val_scaled = scaler.transform(X_val) if X_val is not None else None
    
    logger.info(f"Features normalized using {method} scaling")
    return X_train_scaled, X_test_scaled, X_val_scaled, scaler


def encode_labels(
    y_train: Union[np.ndarray, pd.Series],
    y_test: Optional[Union[np.ndarray, pd.Series]] = None,
    y_val: Optional[Union[np.ndarray, pd.Series]] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], LabelEncoder]:
    """
    Encode categorical labels to integers.
    
    Args:
        y_train: Training labels
        y_test: Test labels (optional)
        y_val: Validation labels (optional)
    
    Returns:
        Encoded y_train, y_test, y_val, and fitted encoder
    """
    encoder = LabelEncoder()
    
    # Fit encoder on training labels
    y_train_encoded = encoder.fit_transform(y_train)
    
    # Transform test and validation labels if provided
    y_test_encoded = encoder.transform(y_test) if y_test is not None else None
    y_val_encoded = encoder.transform(y_val) if y_val is not None else None
    
    logger.info(f"Labels encoded: {encoder.classes_}")
    return y_train_encoded, y_test_encoded, y_val_encoded, encoder


def shuffle_data(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    random_state: int = 42
) -> Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]:
    """
    Shuffle data randomly.
    
    Args:
        X: Feature matrix
        y: Target vector
        random_state: Random seed for reproducibility
    
    Returns:
        Shuffled X, y
    """
    X_shuffled, y_shuffled = shuffle(X, y, random_state=random_state)
    logger.info("Data shuffled")
    return X_shuffled, y_shuffled


def get_data_info(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series]
) -> dict:
    """
    Get basic information about the dataset.
    
    Args:
        X: Feature matrix
        y: Target vector
    
    Returns:
        Dictionary with dataset information
    """
    info = {
        'n_samples': len(X),
        'n_features': X.shape[1] if len(X.shape) > 1 else 1,
        'feature_names': list(X.columns) if isinstance(X, pd.DataFrame) else None,
        'n_classes': len(np.unique(y)),
        'class_distribution': np.bincount(y) if len(np.unique(y)) < 20 else None,
        'missing_values': pd.isnull(X).sum().sum() if isinstance(X, pd.DataFrame) else np.isnan(X).sum()
    }
    return info


def handle_missing_values(
    X: Union[np.ndarray, pd.DataFrame],
    strategy: str = 'mean'
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Handle missing values in features.
    
    Args:
        X: Feature matrix
        strategy: 'mean', 'median', 'mode', or 'drop'
    
    Returns:
        Feature matrix with handled missing values
    """
    if isinstance(X, pd.DataFrame):
        if strategy == 'mean':
            return X.fillna(X.mean())
        elif strategy == 'median':
            return X.fillna(X.median())
        elif strategy == 'mode':
            return X.fillna(X.mode().iloc[0])
        elif strategy == 'drop':
            return X.dropna()
        else:
            raise ValueError("strategy must be 'mean', 'median', 'mode', or 'drop'")
    else:
        # For numpy arrays
        if strategy == 'mean':
            return np.where(np.isnan(X), np.nanmean(X, axis=0), X)
        elif strategy == 'median':
            return np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
        else:
            raise ValueError("For numpy arrays, only 'mean' and 'median' strategies are supported")


# Example usage
if __name__ == "__main__":
    # Example with dummy data
    from sklearn.datasets import load_iris
    
    # Load example data
    iris = load_iris()
    X, y = iris.data, iris.target
    
    print("=== Data Info ===")
    info = get_data_info(X, y)
    for key, value in info.items():
        print(f"{key}: {value}")
    
    print("\n=== Data Splitting ===")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3)
    
    print("\n=== Feature Normalization ===")
    X_train_scaled, X_test_scaled, _, scaler = normalize_features(X_train, X_test)
    print(f"Original range: [{X_train.min():.2f}, {X_train.max():.2f}]")
    print(f"Scaled range: [{X_train_scaled.min():.2f}, {X_train_scaled.max():.2f}]")
