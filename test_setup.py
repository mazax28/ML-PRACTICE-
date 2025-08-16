#!/usr/bin/env python3
"""
Test script to verify the ML monorepo setup

This script tests:
1. All required libraries are installed
2. Shared utilities can be imported
3. Basic ML workflow works
4. Directory structure is correct
"""

import sys
import os
from pathlib import Path

print("🧪 Testing ML Monorepo Setup...")
print("=" * 50)

# Test 1: Library imports
print("\n1. Testing library imports...")
try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import sklearn
    import tensorflow as tf
    print("   ✅ Core ML libraries imported successfully")
    print(f"   - NumPy: {np.__version__}")
    print(f"   - Pandas: {pd.__version__}")
    print(f"   - Scikit-learn: {sklearn.__version__}")
    print(f"   - TensorFlow: {tf.__version__}")
except ImportError as e:
    print(f"   ❌ Library import failed: {e}")
    sys.exit(1)

# Test 2: Shared utilities
print("\n2. Testing shared utilities...")
try:
    from shared.preprocessing import split_data, normalize_features, get_data_info
    from shared.visualization import plot_confusion_matrix, plot_feature_importance
    print("   ✅ Shared utilities imported successfully")
except ImportError as e:
    print(f"   ❌ Shared utilities import failed: {e}")
    print(f"   Current directory: {os.getcwd()}")
    print(f"   Python path: {sys.path}")

# Test 3: Basic ML workflow
print("\n3. Testing basic ML workflow...")
try:
    from sklearn.datasets import load_iris
    from sklearn.tree import DecisionTreeClassifier
    
    # Load data
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # Use shared utilities
    data_info = get_data_info(X, y)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3)
    
    # Train model
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    accuracy = (y_pred == y_test).mean()
    
    print(f"   ✅ Basic ML workflow completed")
    print(f"   - Dataset: {data_info['n_samples']} samples, {data_info['n_features']} features")
    print(f"   - Training set: {len(X_train)} samples")
    print(f"   - Test set: {len(X_test)} samples")
    print(f"   - Test accuracy: {accuracy:.3f}")
    
except Exception as e:
    print(f"   ❌ ML workflow failed: {e}")

# Test 4: Directory structure
print("\n4. Testing directory structure...")
required_dirs = [
    "datasets/raw",
    "datasets/processed", 
    "shared",
    "models/Iris_Classifier",
    "models/MNIST_CNN"
]

required_files = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "shared/__init__.py",
    "shared/preprocessing.py",
    "shared/visualization.py",
    "models/Iris_Classifier/config.yaml",
    "models/Iris_Classifier/README.md",
    "models/Iris_Classifier/scripts/train.py",
    "models/MNIST_CNN/config.yaml",
    "models/MNIST_CNN/README.md", 
    "models/MNIST_CNN/scripts/train.py"
]

all_good = True
for directory in required_dirs:
    if Path(directory).exists():
        print(f"   ✅ {directory}/")
    else:
        print(f"   ❌ Missing directory: {directory}/")
        all_good = False

for file_path in required_files:
    if Path(file_path).exists():
        print(f"   ✅ {file_path}")
    else:
        print(f"   ❌ Missing file: {file_path}")
        all_good = False

# Final result
print("\n" + "=" * 50)
if all_good:
    print("🎉 SUCCESS: ML Monorepo setup is complete!")
    print("\n📚 Next steps:")
    print("   1. cd models/Iris_Classifier")
    print("   2. python scripts/train.py")
    print("   3. Explore the generated plots and results")
    print("\n🚀 Happy Machine Learning!")
else:
    print("❌ ISSUES FOUND: Some components are missing")
    print("Please check the setup and try again")

print("=" * 50)
