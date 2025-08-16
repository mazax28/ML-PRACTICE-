"""
Shared visualization utilities for Machine Learning projects.

This module contains common plotting functions for model evaluation
and data analysis that can be reused across different ML models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.metrics import precision_recall_curve, accuracy_score
from typing import List, Optional, Union
import warnings

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
warnings.filterwarnings('ignore')


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    figsize: tuple = (8, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot confusion matrix with nice formatting.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of classes (optional)
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot (optional)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Add accuracy to the title
    accuracy = accuracy_score(y_true, y_pred)
    plt.suptitle(f"{title} (Accuracy: {accuracy:.3f})")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.tight_layout()
    plt.show()


def plot_training_history(
    history: dict,
    metrics: List[str] = ['loss', 'accuracy'],
    figsize: tuple = (15, 5),
    save_path: Optional[str] = None
) -> None:
    """
    Plot training history for multiple metrics.
    
    Args:
        history: Training history dictionary (from Keras history or custom dict)
        metrics: List of metrics to plot
        figsize: Figure size
        save_path: Path to save the plot (optional)
    """
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    if n_metrics == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Plot training metric
        if metric in history:
            ax.plot(history[metric], label=f'Training {metric}', marker='o')
        
        # Plot validation metric if available
        val_metric = f'val_{metric}'
        if val_metric in history:
            ax.plot(history[val_metric], label=f'Validation {metric}', marker='s')
        
        ax.set_title(f'{metric.title()} Over Time')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.title())
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Training History')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.tight_layout()
    plt.show()


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "ROC Curve",
    figsize: tuple = (8, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot ROC curve for binary or multiclass classification.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        class_names: Names of classes (optional)
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=figsize)
    
    # Binary classification
    if y_prob.ndim == 1 or y_prob.shape[1] == 2:
        if y_prob.ndim > 1:
            y_prob = y_prob[:, 1]  # Use positive class probabilities
        
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
    
    # Multiclass classification
    else:
        from sklearn.preprocessing import LabelBinarizer
        lb = LabelBinarizer()
        y_true_bin = lb.fit_transform(y_true)
        
        for i in range(y_prob.shape[1]):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            
            class_name = class_names[i] if class_names else f'Class {i}'
            plt.plot(fpr, tpr, lw=2, 
                    label=f'{class_name} (AUC = {roc_auc:.2f})')
    
    # Plot diagonal line
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_feature_importance(
    importance_scores: np.ndarray,
    feature_names: Optional[List[str]] = None,
    title: str = "Feature Importance",
    top_k: Optional[int] = None,
    figsize: tuple = (10, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot feature importance scores.
    
    Args:
        importance_scores: Feature importance scores
        feature_names: Names of features (optional)
        title: Plot title
        top_k: Show only top k features (optional)
        figsize: Figure size
        save_path: Path to save the plot (optional)
    """
    if feature_names is None:
        feature_names = [f'Feature {i}' for i in range(len(importance_scores))]
    
    # Create DataFrame for easy sorting
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    }).sort_values('importance', ascending=True)
    
    # Select top k features if specified
    if top_k:
        df = df.tail(top_k)
    
    plt.figure(figsize=figsize)
    plt.barh(df['feature'], df['importance'])
    plt.xlabel('Importance Score')
    plt.title(title)
    plt.grid(axis='x', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.tight_layout()
    plt.show()


def plot_model_comparison(
    model_names: List[str],
    scores: List[float],
    metric_name: str = "Accuracy",
    title: Optional[str] = None,
    figsize: tuple = (10, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot comparison of multiple models.
    
    Args:
        model_names: List of model names
        scores: List of scores for each model
        metric_name: Name of the metric being compared
        title: Plot title (optional)
        figsize: Figure size
        save_path: Path to save the plot (optional)
    """
    if title is None:
        title = f"Model Comparison - {metric_name}"
    
    # Sort by score for better visualization
    sorted_data = sorted(zip(model_names, scores), key=lambda x: x[1], reverse=True)
    sorted_names, sorted_scores = zip(*sorted_data)
    
    plt.figure(figsize=figsize)
    bars = plt.bar(sorted_names, sorted_scores, color=plt.cm.viridis(np.linspace(0, 1, len(sorted_names))))
    
    # Add value labels on bars
    for bar, score in zip(bars, sorted_scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.xlabel('Models')
    plt.ylabel(metric_name)
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.tight_layout()
    plt.show()


def plot_data_distribution(
    data: Union[np.ndarray, pd.DataFrame],
    target: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
    title: str = "Data Distribution",
    figsize: tuple = (15, 10),
    save_path: Optional[str] = None
) -> None:
    """
    Plot distribution of features, optionally grouped by target.
    
    Args:
        data: Feature data
        target: Target labels (optional)
        feature_names: Names of features (optional)
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot (optional)
    """
    if isinstance(data, np.ndarray):
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(data.shape[1])]
        df = pd.DataFrame(data, columns=feature_names)
    else:
        df = data.copy()
        feature_names = df.columns.tolist()
    
    if target is not None:
        df['target'] = target
    
    n_features = len(feature_names)
    n_cols = min(4, n_features)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for i, feature in enumerate(feature_names):
        ax = axes[i] if i < len(axes) else None
        if ax is None:
            break
        
        if target is not None:
            # Plot distributions grouped by target
            for target_class in np.unique(target):
                subset = df[df['target'] == target_class][feature]
                ax.hist(subset, alpha=0.6, label=f'Class {target_class}', bins=20)
            ax.legend()
        else:
            # Plot single distribution
            ax.hist(df[feature], bins=20, alpha=0.7)
        
        ax.set_xlabel(feature)
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution of {feature}')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle(title)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.tight_layout()
    plt.show()


def plot_learning_curve(
    train_sizes: np.ndarray,
    train_scores: np.ndarray,
    val_scores: np.ndarray,
    title: str = "Learning Curve",
    figsize: tuple = (10, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot learning curve showing training and validation scores vs dataset size.
    
    Args:
        train_sizes: Array of training set sizes
        train_scores: Training scores for each size
        val_scores: Validation scores for each size
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot (optional)
    """
    plt.figure(figsize=figsize)
    
    # Calculate mean and std
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    # Plot training scores
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                     alpha=0.1, color='blue')
    
    # Plot validation scores
    plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation score')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                     alpha=0.1, color='red')
    
    plt.xlabel('Training Set Size')
    plt.ylabel('Score')
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.tight_layout()
    plt.show()


# Example usage
if __name__ == "__main__":
    # Example with dummy data
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    
    # Load example data
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Train a simple model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    print("=== Visualization Examples ===")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, class_names=iris.target_names,
                         title="Iris Classification - Confusion Matrix")
    
    # Plot feature importance
    plot_feature_importance(model.feature_importances_, feature_names=iris.feature_names,
                           title="Feature Importance - Decision Tree")
    
    # Plot data distribution
    plot_data_distribution(X, y, feature_names=iris.feature_names,
                          title="Iris Dataset - Feature Distributions")
