# Iris Classifier 🌸

A beginner-friendly Decision Tree classifier for the famous Iris dataset. This model demonstrates the complete machine learning workflow using our shared utilities.

## 📋 Model Overview

**Problem Type**: Multi-class classification (3 classes)  
**Algorithm**: Decision Tree Classifier  
**Dataset**: Iris flower measurements  
**Goal**: Classify iris flowers into 3 species based on sepal and petal measurements

## 🎯 Purpose

This model serves as a **beginner introduction** to:
- Loading and exploring datasets
- Preprocessing data (scaling, splitting)
- Training classification models
- Evaluating model performance
- Making predictions on new data

## 📊 Dataset

The Iris dataset contains:
- **150 samples** (50 per species)
- **4 features**: sepal length, sepal width, petal length, petal width
- **3 classes**: Setosa, Versicolor, Virginica
- **No missing values**
- **Well-balanced classes**

## 🚀 Quick Start

### Option 1: Interactive Exploration (Recommended for beginners)
```bash
# Navigate to the model directory
cd models/Iris_Classifier

# Launch Jupyter
jupyter lab notebooks/iris_classifier_exploration.ipynb
```

### Option 2: Automated Training
```bash
# Navigate to the model directory
cd models/Iris_Classifier

# Train with default configuration
python scripts/train.py

# Train with custom config
python scripts/train.py --config my_config.yaml
```

## ⚙️ Configuration

Edit `config.yaml` to customize:

```yaml
# Try different models
model:
  type: "RandomForestClassifier"  # or "LogisticRegression"
  hyperparameters:
    n_estimators: 100
    max_depth: 5
    random_state: 42

# Adjust data splitting
dataset:
  test_size: 0.2          # 20% for testing
  validation_size: 0.2    # 20% for validation (optional)

# Choose preprocessing options
preprocessing:
  normalize_features: true
  normalization_method: "minmax"  # or "standard"
```

## 📈 Expected Results

With default settings, you should expect:
- **Accuracy**: ~95-98%
- **Most important features**: Petal length and width
- **Easiest to classify**: Setosa (very distinct)
- **Harder to separate**: Versicolor vs Virginica

## 📁 Files Structure

```
Iris_Classifier/
├── config.yaml                          # Model configuration
├── notebooks/
│   └── iris_classifier_exploration.ipynb # Interactive analysis
├── scripts/
│   └── train.py                         # Automated training script
├── saved_models/                        # Trained models (created after training)
├── plots/                              # Generated visualizations
├── results/                            # Training results and metrics
└── README.md                           # This file
```

## 🔍 What You'll Learn

### Beginner Concepts
- Dataset exploration and visualization
- Train/test splitting
- Feature scaling and normalization
- Model training and evaluation
- Confusion matrices and classification reports

### Intermediate Concepts
- Cross-validation for robust evaluation
- Hyperparameter tuning via configuration
- Feature importance analysis
- Model saving and loading
- Structured ML project organization

## 📊 Key Visualizations

The model generates several helpful plots:
1. **Feature distributions** by species
2. **Confusion matrix** showing classification performance
3. **Feature importance** ranking
4. **ROC curves** for each class (if enabled)

## 🛠️ Customization Ideas

Try these modifications to learn more:

### Easy Modifications
- Change `max_depth` in config.yaml (try 3, 10, None)
- Try different train/test splits (0.2, 0.3, 0.4)
- Switch to MinMax normalization

### Intermediate Modifications
- Add validation set for better evaluation
- Try RandomForest or LogisticRegression
- Experiment with different random seeds
- Add more evaluation metrics

### Advanced Modifications
- Implement feature selection
- Add hyperparameter tuning with GridSearch
- Try ensemble methods
- Add cross-validation curves

## 🤔 Common Questions

**Q: Why does the model perform so well?**  
A: The Iris dataset is intentionally simple and clean - real datasets are much messier!

**Q: Which features are most important?**  
A: Usually petal measurements (length and width) are more discriminative than sepal measurements.

**Q: Can I use this for other datasets?**  
A: Yes! The structure is designed to be easily adaptable. Just modify the data loading section.

## 🔗 Related Models

After mastering this model, try:
- **MNIST_CNN**: Image classification with neural networks
- **Custom datasets**: Apply the same structure to your own data
- **Time series models**: For sequential data analysis

## 📚 Learning Resources

- [Decision Trees Explained](https://scikit-learn.org/stable/modules/tree.html)
- [Iris Dataset Background](https://en.wikipedia.org/wiki/Iris_flower_data_set)
- [Classification Metrics Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

**Next Step**: Once you understand this model, try the MNIST_CNN for a more challenging deep learning problem! 🧠
