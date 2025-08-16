# MNIST CNN 🧠

A beginner-friendly Convolutional Neural Network for classifying handwritten digits from the MNIST dataset. This model introduces deep learning concepts using TensorFlow/Keras.

## 📋 Model Overview

**Problem Type**: Multi-class image classification (10 classes)  
**Algorithm**: Convolutional Neural Network (CNN)  
**Dataset**: MNIST handwritten digits  
**Goal**: Classify 28x28 grayscale images of digits (0-9)

## 🎯 Purpose

This model serves as a **beginner introduction** to:
- Deep learning and neural networks
- Convolutional layers and feature extraction
- Image preprocessing for neural networks
- Training with TensorFlow/Keras
- GPU acceleration (if available)
- Deep learning best practices

## 📊 Dataset

The MNIST dataset contains:
- **70,000 images** (60,000 training + 10,000 test)
- **28x28 grayscale pixels** (784 features per image)
- **10 classes**: digits 0-9
- **No missing values**
- **Balanced classes**

## 🚀 Quick Start

### Option 1: Automated Training (Recommended)
```bash
# Navigate to the model directory
cd models/MNIST_CNN

# Train with default configuration
python scripts/train.py

# Train with custom config
python scripts/train.py --config my_config.yaml
```

### Option 2: Interactive Exploration
```bash
# Navigate to the model directory
cd models/MNIST_CNN

# Launch Jupyter (notebook coming soon)
jupyter lab notebooks/
```

## ⚙️ Configuration

Edit `config.yaml` to customize the CNN:

```yaml
# Model architecture
model:
  architecture:
    conv_layers:
      - filters: 64      # Try 16, 32, 128
        kernel_size: [3, 3]
        activation: "relu"
    dense_layers:
      - units: 128       # Try 32, 64, 256
        dropout_rate: 0.3 # Prevent overfitting

# Training settings
training:
  epochs: 15           # More epochs for better accuracy
  batch_size: 64       # Smaller batch = more updates
  learning_rate: 0.0005 # Lower for more stable training

# Hardware
hardware:
  use_gpu: true        # Enable if you have GPU
```

## 📈 Expected Results

With default settings, you should expect:
- **Accuracy**: ~98-99%
- **Training time**: 2-5 minutes (GPU) / 10-15 minutes (CPU)
- **Model size**: ~200KB
- **Parameters**: ~100K trainable parameters

## 🏗️ Model Architecture

The CNN consists of:
1. **Conv2D layers**: Extract visual features
2. **MaxPooling**: Reduce spatial dimensions
3. **Flatten**: Convert to 1D for dense layers
4. **Dense layers**: Final classification
5. **Dropout**: Prevent overfitting

```
Input (28x28x1) → Conv2D (32) → MaxPool → 
Conv2D (64) → MaxPool → Flatten → 
Dense (64) → Dropout → Output (10)
```

## 📁 Files Structure

```
MNIST_CNN/
├── config.yaml                    # Model configuration
├── notebooks/                     # Interactive analysis (coming soon)
├── scripts/
│   └── train.py                   # Automated training script
├── saved_models/                  # Trained models
├── plots/                         # Generated visualizations
├── results/                       # Training results and metrics
├── logs/                          # Training logs
└── README.md                      # This file
```

## 🔍 What You'll Learn

### Beginner Deep Learning Concepts
- Convolutional layers and feature maps
- Pooling operations and spatial reduction
- Neural network training and backpropagation
- Loss functions and optimization
- Overfitting and regularization (dropout)

### Intermediate Concepts
- GPU acceleration and training speed
- Learning rate scheduling
- Early stopping and model checkpoints
- Data normalization for neural networks
- Model evaluation and visualization

### Advanced Concepts
- Mixed precision training
- Data augmentation techniques
- Model architecture design
- Hyperparameter optimization

## 📊 Key Visualizations

The model generates several helpful plots:
1. **Training history** (loss and accuracy curves)
2. **Confusion matrix** showing per-digit performance
3. **Sample predictions** with correct/incorrect classifications
4. **Model architecture** visualization

## 🛠️ Customization Ideas

Try these modifications to learn more:

### Easy Modifications
- Change number of filters (16, 32, 64, 128)
- Adjust dropout rate (0.2, 0.5, 0.7)
- Modify learning rate (0.01, 0.001, 0.0001)
- Change batch size (32, 64, 256)

### Intermediate Modifications
- Add more convolutional layers
- Try different activation functions (tanh, leaky_relu)
- Implement data augmentation
- Add batch normalization layers

### Advanced Modifications
- Implement custom CNN architectures
- Add attention mechanisms
- Try transfer learning
- Experiment with different optimizers

## 🤔 Common Questions

**Q: Why use CNN for image classification?**  
A: CNNs are designed for spatial data and can automatically learn visual features like edges and patterns.

**Q: How long does training take?**  
A: With GPU: 2-5 minutes. With CPU: 10-15 minutes for 10 epochs.

**Q: What if I don't have a GPU?**  
A: Set `use_gpu: false` in config.yaml. Training will be slower but still work.

**Q: Why do we normalize pixel values?**  
A: Neural networks train better with inputs in range [0,1] rather than [0,255].

## ⚡ Performance Tips

### For Better Accuracy
- Increase number of epochs
- Add data augmentation
- Use more filters in conv layers
- Reduce learning rate

### For Faster Training
- Enable GPU usage
- Increase batch size (if you have enough memory)
- Use mixed precision training
- Reduce model complexity

### For Better Generalization
- Add dropout layers
- Use data augmentation
- Implement early stopping
- Use cross-validation

## 🔗 Related Models

After mastering this model, try:
- **Fashion-MNIST**: Clothing classification
- **CIFAR-10**: Color image classification
- **Custom Image Classification**: Your own image datasets
- **Object Detection**: Locating objects in images

## 📚 Learning Resources

- [CNN Explained](https://cs231n.github.io/convolutional-networks/)
- [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)
- [Deep Learning with Python](https://www.manning.com/books/deep-learning-with-python)
- [MNIST Benchmark Results](http://yann.lecun.com/exdb/mnist/)

## 🐛 Troubleshooting

**Memory errors**: Reduce batch_size in config.yaml  
**Slow training**: Enable GPU or reduce model size  
**Poor accuracy**: Increase epochs or learning rate  
**Overfitting**: Add dropout or reduce model complexity

---

**Next Step**: Once you understand CNNs, try more complex architectures like ResNet or experiment with your own image datasets! 🖼️
