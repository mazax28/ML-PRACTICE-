"""
Shared utilities for Machine Learning projects.

This package contains common preprocessing and visualization functions
that can be reused across different ML models in the monorepo.
"""

from .preprocessing import (
    split_data,
    normalize_features,
    encode_labels,
    shuffle_data,
    get_data_info,
    handle_missing_values
)

from .visualization import (
    plot_confusion_matrix,
    plot_training_history,
    plot_roc_curve,
    plot_feature_importance,
    plot_model_comparison,
    plot_data_distribution,
    plot_learning_curve
)

__version__ = "1.0.0"
__all__ = [
    # Preprocessing functions
    "split_data",
    "normalize_features", 
    "encode_labels",
    "shuffle_data",
    "get_data_info",
    "handle_missing_values",
    # Visualization functions
    "plot_confusion_matrix",
    "plot_training_history", 
    "plot_roc_curve",
    "plot_feature_importance",
    "plot_model_comparison",
    "plot_data_distribution",
    "plot_learning_curve"
]
