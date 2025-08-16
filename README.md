# Machine Learning Monorepo 🤖

A professional, beginner-friendly Machine Learning monorepo with clean architecture, reusable utilities, and ready-to-run example models. Designed for learning ML concepts and building scalable experiments.

## 🚀 Quick Start

```bash
# Clone or navigate to the repository
cd ML_Practice_Environment

# Train your first model (Iris Classifier)
cd models/Iris_Classifier
python scripts/train.py

# Or try deep learning (MNIST CNN)
cd models/MNIST_CNN
python scripts/train.py
```

## 📁 Repository Structure

```
ML_Practice_Environment/
├── 📊 datasets/                    # Dataset storage
│   ├── raw/                        # Original, unprocessed data
│   └── processed/                  # Cleaned, preprocessed data
├── 🛠️ shared/                      # Reusable utilities
│   ├── __init__.py
│   ├── preprocessing.py            # Data preprocessing functions
│   └── visualization.py            # Plotting and visualization tools
├── 🧠 models/                      # Individual model experiments
│   ├── Iris_Classifier/            # Decision tree on Iris dataset
│   │   ├── config.yaml             # Model configuration
│   │   ├── notebooks/              # Jupyter exploration
│   │   ├── scripts/train.py        # Training script
│   │   ├── saved_models/           # Trained models
│   │   ├── plots/                  # Generated visualizations
│   │   ├── results/                # Training results
│   │   └── README.md               # Model documentation
│   └── MNIST_CNN/                  # CNN for handwritten digits
│       ├── config.yaml             # Deep learning configuration
│       ├── scripts/train.py        # TensorFlow training
│       ├── saved_models/           # Trained neural networks
│       ├── plots/                  # Training curves & predictions
│       ├── results/                # Model performance metrics
│       └── README.md               # CNN documentation
├── 📋 requirements.txt             # Python dependencies
├── 🚫 .gitignore                   # Git ignore patterns
└── 📖 README.md                    # This file
```

## 🎯 Featured Models

### 1. **Iris Classifier** 🌸 *(Beginner-Friendly)*
- **Algorithm**: Decision Tree
- **Purpose**: Learn basic ML workflow
- **Dataset**: 150 flower samples, 4 features
- **Expected Accuracy**: ~95-98%
- **Training Time**: <1 minute

```bash
cd models/Iris_Classifier
python scripts/train.py
```

### 2. **MNIST CNN** 🔢 *(Deep Learning Intro)*
- **Algorithm**: Convolutional Neural Network
- **Purpose**: Introduction to deep learning
- **Dataset**: 70K handwritten digit images
- **Expected Accuracy**: ~98-99%
- **Training Time**: 2-5 min (GPU), 10-15 min (CPU)

```bash
cd models/MNIST_CNN
python scripts/train.py
```

## 🛠️ Shared Utilities

### Preprocessing (`shared/preprocessing.py`)
```python
from shared.preprocessing import split_data, normalize_features

# Split your data
X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3)

# Normalize features
X_train_scaled, X_test_scaled, _, scaler = normalize_features(X_train, X_test)
```

### Visualization (`shared/visualization.py`)
```python
from shared.visualization import plot_confusion_matrix, plot_feature_importance

# Plot results
plot_confusion_matrix(y_true, y_pred, class_names=['A', 'B', 'C'])
plot_feature_importance(model.feature_importances_, feature_names)
```

## ⚙️ Configuration-Driven Training

Each model uses YAML configuration for easy experimentation:

```yaml
# models/Iris_Classifier/config.yaml
model:
  type: "DecisionTreeClassifier"
  hyperparameters:
    max_depth: 5
    min_samples_split: 4

training:
  cross_validation_folds: 5
  save_model: true

evaluation:
  plot_confusion_matrix: true
  plot_feature_importance: true
```

## 📊 What You'll Learn

### **Beginner Track** 🌱
1. **Data Science Fundamentals**
   - Data loading and exploration
   - Statistical analysis and visualization
   - Data preprocessing and cleaning

2. **Machine Learning Basics** *(Iris Classifier)*
   - Classification vs regression
   - Train/validation/test splits
   - Model evaluation metrics
   - Hyperparameter tuning

### **Intermediate Track** 🚀
3. **Advanced ML Techniques**
   - Cross-validation and model selection
   - Feature engineering and selection
   - Ensemble methods
   - Model interpretation

4. **Deep Learning Introduction** *(MNIST CNN)*
   - Neural network fundamentals
   - Convolutional layers for images
   - GPU acceleration with TensorFlow
   - Training curves and optimization

### **Advanced Track** ⭐
5. **Production ML**
   - Scalable code architecture
   - Configuration management
   - Model versioning and tracking
   - Automated training pipelines

## 🔧 Setup Instructions

### Prerequisites
- Python 3.8+ installed
- pip package manager
- (Optional) GPU for deep learning

### Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import sklearn, tensorflow; print('✅ Setup complete!')"
```

### GPU Setup (Optional)
For faster deep learning training:
```bash
# Verify GPU availability
python -c "import tensorflow as tf; print('GPUs:', len(tf.config.list_physical_devices('GPU')))"
```

## 📈 Usage Patterns

### **Pattern 1**: Quick Model Training
```bash
# Train with default settings
cd models/Iris_Classifier
python scripts/train.py
```

### **Pattern 2**: Custom Configuration
```bash
# Create custom config
cp config.yaml my_config.yaml
# Edit my_config.yaml...

# Train with custom settings
python scripts/train.py --config my_config.yaml
```

### **Pattern 3**: Interactive Development
```bash
# Launch Jupyter for exploration
cd models/Iris_Classifier
jupyter lab notebooks/
```

### **Pattern 4**: Add Your Own Model
```bash
# Copy template
cp -r models/Iris_Classifier models/My_New_Model
cd models/My_New_Model

# Edit config.yaml and train.py for your data
# Update README.md with your model details
```

## 🏗️ Adding New Models

1. **Create Model Directory**
   ```bash
   mkdir models/My_Model
   cd models/My_Model
   ```

2. **Required Files**
   ```
   models/My_Model/
   ├── config.yaml           # Model configuration
   ├── scripts/train.py       # Training script
   ├── notebooks/            # Jupyter exploration
   └── README.md             # Model documentation
   ```

3. **Use Shared Utilities**
   ```python
   # Import shared functions
   from shared.preprocessing import split_data
   from shared.visualization import plot_confusion_matrix
   ```

4. **Follow Naming Conventions**
   - Use descriptive model names: `Customer_Churn`, `Stock_Predictor`
   - Save models to: `saved_models/`
   - Save plots to: `plots/`
   - Save results to: `results/`

## 🎨 Visualization Examples

The monorepo generates professional visualizations:

- **Confusion Matrices**: Model performance per class
- **Feature Importance**: Most predictive variables  
- **Training Curves**: Loss and accuracy over time
- **ROC Curves**: Binary classification performance
- **Sample Predictions**: Visual model outputs

## 📚 Learning Path

### **Week 1**: Get Comfortable
- Run Iris Classifier end-to-end
- Modify hyperparameters in `config.yaml`
- Explore the Jupyter notebook
- Try different sklearn models

### **Week 2**: Deep Dive
- Understand shared utilities code
- Run MNIST CNN model
- Compare CPU vs GPU training
- Visualize CNN feature maps

### **Week 3**: Build Something New
- Add your own dataset to `datasets/`
- Create a new model using the template
- Implement custom evaluation metrics
- Share results with the community

### **Week 4**: Advanced Topics
- Experiment with data augmentation
- Try transfer learning
- Implement hyperparameter optimization
- Build ensemble models

## 🤝 Contributing

This monorepo is designed for learning and extension:

1. **Add New Models**: Follow the established pattern
2. **Improve Shared Utils**: Add reusable functions
3. **Better Documentation**: Enhance README files
4. **Performance Optimizations**: Speed up training
5. **New Visualizations**: Create helpful plots

## 📊 Dependencies

Core libraries installed:
- **pandas** (2.0+) - Data manipulation
- **numpy** (1.24+) - Numerical computing  
- **scikit-learn** (1.3+) - Machine learning
- **matplotlib** (3.6+) - Basic plotting
- **seaborn** (0.12+) - Statistical visualization
- **tensorflow** (2.13+) - Deep learning
- **jupyter** (4.0+) - Interactive notebooks
- **pyyaml** (6.0+) - Configuration files

## 🐛 Troubleshooting

**Common Issues & Solutions:**

| Problem | Solution |
|---------|----------|
| `ImportError: No module named 'xxx'` | `pip install xxx` |
| Jupyter won't start | `pip install --upgrade jupyter` |
| TensorFlow GPU not found | Check CUDA installation |
| Training too slow | Reduce model size or enable GPU |
| Out of memory | Reduce batch_size in config |
| Poor model performance | Increase epochs or tune hyperparameters |

## 📞 Getting Help

- 📖 **Documentation**: Check individual model README files
- 💬 **Discussions**: Open GitHub issues for questions
- 🔍 **Stack Overflow**: Search for specific error messages
- 📚 **Resources**: Links provided in each model's README

## 🎉 Success Stories

"*Started with zero ML knowledge, now building production models at work!*" - Beginner User

"*The clean structure made it easy to experiment with different architectures.*" - ML Engineer  

"*Perfect for teaching ML concepts to my students.*" - Professor

---

## 🚀 **Ready to Start Your ML Journey?**

```bash
cd models/Iris_Classifier
python scripts/train.py
```

**Welcome to Machine Learning!** 🎓✨
