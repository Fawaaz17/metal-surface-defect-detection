# Comparative Analysis of Deep Learning Models for Automated Metal Surface Defect Detection

This repository contains the complete codebase and architecture for an industrial-grade computer vision and deep learning system designed to detect and classify surface defects on hot-rolled steel plates. It is implemented using the **NEU Metal Surface Defect Dataset**, which covers 6 defect classes: Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, and Scratches.

---

## 1. System Architecture

The workflow incorporates Digital Image Processing (DIP), Computer Vision (CV), and Deep Learning (DL) stages in a unified sequence:

```
[Input Image (Grayscale)]
           │
           ▼
┌────────────────────────────────────────────────────────┐
│               DIP & CV PREPROCESSING PIPELINE          │
│  - Grayscale conversion & Resize to 224x224            │
│  - Noise reduction: Gaussian Blur                      │
│  - DIP Feature: CLAHE (Contrast limited equalization)  │
│  - CV Feature: Morphological Gradient + Sobel Filter  │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│              TRI-CHANNEL FEATURE FUSION                │
│  - Channel 0: CLAHE Enhanced Grayscale                 │
│  - Channel 1: Morphological Edge Composite             │
│  - Channel 2: Original Normalized Grayscale            │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌──────────────────────────┴─────────────────────────────┐
│                 CLASSIFIER BACKEND                     │
│  - Custom CNN Architecture                             │
│  - Pretrained MobileNetV2 (Transfer Learning)          │
│  - Pretrained ResNet50 (Transfer Learning)            │
│  - Pretrained EfficientNetB0 (Transfer Learning)       │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌──────────────────────────┴─────────────────────────────┐
│                       OUTPUTS                          │
│  - 6-Class Softmax Probability Distribution            │
│  - Grad-CAM Spatial Defect Heatmap Overlay             │
│  - Accuracy, Precision, Recall, F1 Metrics Reports    │
└────────────────────────────────────────────────────────┘
```

---

## 2. Theoretical Breakdown

### A. Digital Image Processing (DIP) & Computer Vision (CV) Pipeline
Steel surface images captured in industrial foundries suffer from non-uniform illumination, oil spots, and high-frequency sensor noise. Directly feeding raw pixels to deep neural networks can lead to overfitting on illumination gradients rather than actual defect geometries. 
Our preprocessing pipeline implements a **Hybrid Feature Fusion** method:
1. **Gaussian Smoothing**: Convolves the image with a Gaussian kernel ($5 \times 5$, $\sigma=1.0$) to suppress high-frequency noise.
   $$G(x, y) = \frac{1}{2\pi\sigma^2} e^{-\frac{x^2+y^2}{2\sigma^2}}$$
2. **CLAHE (DIP Enhancement)**: Enhances local contrast without amplifying background noise, which brings out flat defects like *Patches* and fine-grained textures like *Crazing*.
3. **Morphological Gradient & Sobel Filter (CV Feature Extraction)**: localizes defect contours by taking the difference between dilation and erosion (morphological gradient) and applying a Sobel filter.
   $$\text{Gradient}(I) = (I \oplus B) - (I \ominus B)$$
   This highlights structural boundaries and cracks, helping the network lock onto *Scratches* and *Pitting*.
4. **Tri-Channel Compositing**: Stacks the CLAHE-enhanced grayscale (Channel 0), the Morphological-Edge output (Channel 1), and the original raw intensity image (Channel 2) to build a $(224, 224, 3)$ input tensor. This exposes explicit low-level DIP and CV features directly to the first layer of the deep networks.

### B. Deep Learning Models
The system compares four convolutional neural network backends:
1. **Custom CNN**: Constructed from scratch using 4 convolution blocks (increasing filters: 32, 64, 128, 256) equipped with `BatchNormalization`, `ReLU` activations, and `MaxPooling2D`. Features are compressed using `GlobalAveragePooling2D` rather than a flat dense layer to restrict parameter size and control overfitting.
2. **MobileNetV2**: Built on **Depthwise Separable Convolutions** and **Inverted Residual Blocks with Linear Bottlenecks** to run extremely fast on industrial edge devices.
3. **ResNet50**: Resolves the vanishing gradient problem in very deep networks using **identity skip connections (residual blocks)**.
4. **EfficientNetB0**: Employs a **Compound Scaling Method** that scales depth, width, and resolution using a fixed set of scaling coefficients, achieving optimal feature representations.

### C. Transfer Learning & Fine-Tuning
For the pretrained models, we freeze the ImageNet weights to retain low-level edge and texture detectors, appending a custom classification head:
$$\text{Global Average Pool} \rightarrow \text{Batch Normalization} \rightarrow \text{Dense}(256, \text{ReLU}) \rightarrow \text{Dropout}(0.5) \rightarrow \text{Dense}(6, \text{Softmax})$$
During fine-tuning, the top 20 layers of the base models are unfrozen and trained at a very low learning rate ($\eta = 10^{-5}$) to adapt higher-level feature maps to steel-specific defect categories.

### D. Grad-CAM (Gradient-Weighted Class Activation Mapping)
Grad-CAM computes the gradients of the predicted class score $y^c$ with respect to the feature map activations $A^k$ of the model's final convolutional layer:
$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i, j}^k}$$
The feature maps are then combined using weights $\alpha_k^c$ and passed through a ReLU activation to construct the spatial localization map:
$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$
The resulting heatmap shows exactly where the network is focusing to make its prediction, serving as a critical diagnostic tool.

---

## 3. Project Structure

```
Metal_Defect_Detection/
│
├── dataset/                         # Dataset directory
│   ├── train/
│   │   └── images/                  # crazing, inclusion, patches, etc.
│   └── validation/
│       └── images/
│
├── src/                             # Core Python package
│   ├── config.py                    # Configurations & Hyperparameters
│   ├── preprocessing.py             # DIP & CV pipeline (OpenCV)
│   ├── dataset.py                   # Data loaders & augmentations
│   ├── train.py                     # Training loops & checkpointing
│   ├── evaluate.py                  # Confusion matrices, curves, metrics
│   ├── gradcam.py                   # Grad-CAM heatmap visualization
│   ├── predict.py                   # Single image predictions & dashboards
│   └── models/                      # Deep learning architectures
│       ├── custom_cnn.py
│       ├── pretrained_models.py
│       └── model_factory.py
│
├── outputs/                         # Saved weights & visualization outputs
│   ├── models/
│   ├── plots/
│   ├── results/
│   └── predictions/
│
├── main.py                          # CLI execution script
├── requirements.txt                 # Packages list
└── README.md                        # Documentation
```

---

## 4. Installation and Setup

### Prerequisites
- Python 3.12 (installed in user scope or virtual environment)
- Windows command terminal or PowerShell

### Setup Virtual Environment
Run the following commands in the root of the project directory:
```bash
# Create virtual environment using Python 3.12 launcher
py -3.12 -m venv venv

# Activate virtual environment (PowerShell)
.\venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

---

## 5. Usage Guide

The unified Command Line Interface (CLI) is managed via `main.py`.

### A. Train Models
To train a single model (e.g. Custom CNN):
```bash
python main.py --mode train --model custom_cnn --epochs 20
```
To train all four models sequentially:
```bash
python main.py --mode train --model all --epochs 20
```
To run fine-tuning on pretrained models, add the `--fine_tune` flag:
```bash
python main.py --mode train --model mobilenetv2 --epochs 20 --fine_tune
```

### B. Evaluate a Model
To evaluate a trained model's performance on the validation set, creating learning curves and confusion matrices:
```bash
python main.py --mode eval --model custom_cnn
```

### C. Run Comparative Analysis
To run validation on all four trained models, generate comparisons, and output a comprehensive performance summary markdown table:
```bash
python main.py --mode compare
```
The table and JSON reports will be saved to `outputs/results/comparative_analysis_report.md`.

### D. Single Image Prediction & Dashboard Visualizer
To run full inference on an image and output a visual dashboard (Original Image, CLAHE, Morphological edges, Grad-CAM overlays, and classification metrics):
```bash
python main.py --mode predict --model custom_cnn --image "dataset/validation/images/crazing/crazing_241.jpg"
```
The output dashboard image will be saved under `outputs/predictions/`.
