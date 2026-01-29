# SEN4107 – Traffic Sign Classification using CNN (GTSRB)

## Project Overview

This project is part of the SEN4107 – Introduction to Neural Networks course.
The objective is to implement, train, and compare two Convolutional Neural Network (CNN)
architectures for multi-class traffic sign recognition using the
German Traffic Sign Recognition Benchmark (GTSRB).

Two models are developed from scratch in PyTorch:

- Model 1: Baseline CNN  
- Model 2: Improved CNN (Deeper architecture + Batch Normalization + Dropout)

Both models are trained on the same dataset split and evaluated using identical metrics
to ensure a fair comparison.

---

## Dataset

German Traffic Sign Recognition Benchmark (GTSRB)

- Number of classes: 43  
- Training samples: 26,640  
- Testing samples: 12,630  

### Preprocessing

- Resize images to 32 × 32
- Normalize RGB channels to range [-1, 1]

---

## Models

### Model 1 – Baseline CNN

Architecture:

- Conv2D (3 → 16) + ReLU + MaxPooling
- Conv2D (16 → 32) + ReLU + MaxPooling
- Fully Connected Layer (128 units)
- Output Layer (43 classes)

Purpose:
Provides a simple baseline to evaluate performance.

---

### Model 2 – Improved CNN

Enhancements over Model 1:

- Deeper CNN (3 convolution layers)
- Batch Normalization after each convolution
- Dropout (0.5) before final classification

Architecture:

- Conv(3 → 32) + BatchNorm + ReLU + MaxPool  
- Conv(32 → 64) + BatchNorm + ReLU + MaxPool  
- Conv(64 → 128) + BatchNorm + ReLU + MaxPool  
- Fully Connected (256 units) + Dropout  
- Output Layer (43 classes)

Purpose:
Improve feature extraction, reduce overfitting, and enhance generalization.

---

## Training Setup

- Framework: PyTorch  
- Loss Function: CrossEntropyLoss  
- Optimizer: Adam  
- Learning Rate: 0.001  
- Batch Size: 64  
- Epochs: 5  
- Hardware: GPU if available, otherwise CPU  

---

## Results

| Model | Final Test Accuracy |
|------|--------------------|
| Model 1 (Baseline CNN) | ~88% |
| Model 2 (Improved CNN) | ~95% |

Model 2 improves test accuracy by approximately +7%.

Generated outputs:

- Training loss curves
- Test accuracy curves
- Confusion matrix
- Saved model weights

All figures are stored in the `results/` folder.

---

## Analysis

Model 2 significantly outperforms Model 1 due to:

- Deeper architecture enabling richer feature extraction
- Batch Normalization stabilizing gradients and accelerating convergence
- Dropout reducing overfitting and improving generalization

The confusion matrix further confirms improved classification consistency across classes.

---

## How to Run

Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
