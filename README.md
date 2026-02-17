# Brain Hemorrhage Classification

A deep learning project for automated detection and classification of brain hemorrhage from CT scan images using Convolutional Neural Networks (CNN), AlexNet, and hybrid AlexNet-SVM models.

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Models Implemented](#models-implemented)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Image Preprocessing](#image-preprocessing)
- [Model Architecture](#model-architecture)
- [Performance Metrics](#performance-metrics)
- [Requirements](#requirements)
- [Contributing](#contributing)
- [License](#license)

## 🔍 Overview

Brain hemorrhage is a critical medical condition that requires rapid and accurate diagnosis. This project implements multiple deep learning approaches to automatically classify CT scan images as either showing hemorrhage (positive) or no hemorrhage (negative).

The project compares three different approaches:
1. **Custom CNN** - A custom-built Convolutional Neural Network
2. **AlexNet** - Transfer learning using pre-trained AlexNet
3. **AlexNet-SVM** - Hybrid approach combining AlexNet feature extraction with SVM classification

## 📊 Dataset

- **Total Images**: 200 CT scan images
- **Image Format**: PNG
- **Classes**: Binary classification
  - Class 0: No Hemorrhage (100 images, ID 100-199)
  - Class 1: Hemorrhage Present (100 images, ID 0-99)
- **Image Size**: Resized to 227×227 pixels (for AlexNet) or 32×32 pixels (for custom CNN)
- **Split**: 80% training (160 images), 20% testing (40 images)

### Dataset Structure
```
head_ct/
└── head_ct/
    ├── 000.png
    ├── 001.png
    └── ... (200 images total)
```

## 📁 Project Structure

```
Brain-Hemorrhage-Classification/
├── head_ct/                      # Original CT scan images
│   └── head_ct/
│       └── *.png                 # 200 CT scan images
├── processed_images/             # Preprocessed images
│   └── *.png                     # 200 processed images
├── CNN_Model_training.ipynb      # Main training notebook
├── pre_processing.ipynb          # Image preprocessing pipeline
├── labels.csv                    # Image labels (id, hemorrhage)
├── image_names.csv               # List of image filenames
└── README.md                     # Project documentation
```

## 🤖 Models Implemented

### 1. Custom CNN
A lightweight convolutional neural network designed from scratch with:
- 4 Convolutional layers (10, 20, 30, 40 filters)
- Batch Normalization after each conv layer
- Dropout (0.3 for conv layers, 0.5 for FC layers)
- 2 MaxPooling layers
- 3 Fully Connected layers (300, 300, 2 neurons)
- Input size: 32×32×3
- Training: 100 epochs with Adam optimizer

### 2. AlexNet (Transfer Learning)
Pre-trained AlexNet model fine-tuned for binary classification:
- Frozen feature extraction layers
- Modified final classifier layer (4096 → 2 classes)
- Input size: 227×227×3
- Training: 20 epochs with Adam optimizer (lr=0.0001)

### 3. AlexNet-SVM Hybrid
Combines deep learning feature extraction with traditional machine learning:
- AlexNet for feature extraction (up to FC6 layer)
- Linear SVM for classification
- Feature dimension: 4096
- Kernel: Linear with probability estimates

## 🚀 Installation

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Aryankr0711/Brain-Hemorrhage-Classification.git
cd Brain-Hemorrhage-Classification
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required packages:
```bash
pip install torch torchvision
pip install numpy pandas scikit-learn
pip install opencv-python pillow
pip install tqdm jupyter
```

## 💻 Usage

### 1. Image Preprocessing

Run the preprocessing notebook to prepare images:

```bash
jupyter notebook pre_processing.ipynb
```

The preprocessing pipeline includes:
- Grayscale conversion
- 1-99 percentile intensity clipping
- Normalization (0-255 range)
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Resizing to target dimensions

### 2. Model Training

Open and run the training notebook:

```bash
jupyter notebook CNN_Model_training.ipynb
```

The notebook trains all three models sequentially and provides comparative analysis.

### 3. Training Custom Models

```python
# Example: Training the custom CNN
from torch.utils.data import DataLoader
import torch.optim as optim

# Load dataset
dataset = HemorrhageDataset(csv_path, image_folder, transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Initialize model
model = CNNModel().to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train
for epoch in range(epochs):
    # Training loop
    ...
```

## 📈 Results

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score | Specificity |
|-------|----------|-----------|--------|----------|-------------|
| **Custom CNN** | 65.00% | 100.00% | 26.32% | 41.67% | 100.00% |
| **AlexNet** | **90.00%** | 88.00% | **95.65%** | **91.67%** | 82.35% |
| **AlexNet-SVM** | 87.50% | 84.62% | **95.65%** | 89.80% | 76.47% |

### Key Findings

1. **AlexNet** achieved the best overall performance with 90% accuracy
2. **High Recall** (95.65%) for both AlexNet models - critical for medical diagnosis
3. **Custom CNN** showed high specificity but poor sensitivity
4. **AlexNet-SVM** provides a good balance with slightly lower accuracy but maintains high recall

### Confusion Matrices

**Custom CNN:**
```
[[21  0]
 [14  5]]
```

**AlexNet:**
```
[[14  3]
 [ 1 22]]
```

**AlexNet-SVM:**
```
[[13  4]
 [ 1 22]]
```

## 🔧 Image Preprocessing

The preprocessing pipeline enhances CT scan quality:

```python
def preprocess_image(image_path):
    # Read and convert to grayscale
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Percentile clipping (1-99%)
    lower = np.percentile(img, 1)
    upper = np.percentile(img, 99)
    img = np.clip(img, lower, upper)
    
    # Normalize to 0-255
    img = (img - lower) / (upper - lower + 1e-5)
    img = (img * 255).astype(np.uint8)
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img = clahe.apply(img)
    
    # Resize
    img = cv2.resize(img, TARGET_SIZE)
    
    return img
```

## 🏗️ Model Architecture

### Custom CNN Architecture

```
Input (32×32×3)
    ↓
Conv2d(3→10) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Conv2d(10→20) + BatchNorm + ReLU + Dropout(0.3)
    ↓
MaxPool2d(2×2)
    ↓
Conv2d(20→30) + BatchNorm + ReLU + Dropout(0.3)
    ↓
Conv2d(30→40) + BatchNorm + ReLU + Dropout(0.3)
    ↓
MaxPool2d(2×2)
    ↓
Flatten
    ↓
Linear(2560→300) + BatchNorm + ReLU + Dropout(0.5)
    ↓
Linear(300→300) + BatchNorm + ReLU + Dropout(0.5)
    ↓
Linear(300→2)
    ↓
Output (2 classes)
```

### AlexNet Architecture (Modified)

```
Pre-trained AlexNet Features (Frozen)
    ↓
AdaptiveAvgPool2d
    ↓
Flatten
    ↓
Dropout(0.5)
    ↓
Linear(9216→4096) + ReLU
    ↓
Dropout(0.5)
    ↓
Linear(4096→4096) + ReLU
    ↓
Linear(4096→2)  [Modified for binary classification]
    ↓
Output (2 classes)
```

## 📊 Performance Metrics

The project evaluates models using:

- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value
- **Recall (Sensitivity)**: True positive rate
- **F1 Score**: Harmonic mean of precision and recall
- **Specificity**: True negative rate
- **Confusion Matrix**: Detailed classification breakdown

### Class Imbalance Handling

For the custom CNN, class weights are computed to handle potential imbalance:

```python
weight_for_0 = 1.0 / class_counts[0]
weight_for_1 = 1.0 / class_counts[1]
weights = torch.tensor([weight_for_0, weight_for_1])
criterion = nn.CrossEntropyLoss(weight=weights)
```

## 📦 Requirements

```
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
pandas>=1.3.0
opencv-python>=4.5.0
Pillow>=8.3.0
scikit-learn>=0.24.0
tqdm>=4.62.0
jupyter>=1.0.0
```

## 🔬 Technical Details

### Training Configuration

**Custom CNN:**
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss with class weights
- Batch size: 32
- Epochs: 100

**AlexNet:**
- Optimizer: Adam (lr=0.0001)
- Loss: CrossEntropyLoss
- Batch size: 16
- Epochs: 20
- Feature layers: Frozen
- Trainable: Classifier only

**AlexNet-SVM:**
- Feature extraction: AlexNet (up to FC6)
- Classifier: Linear SVM
- Kernel: Linear
- Probability: Enabled

### Data Augmentation

Images are normalized using ImageNet statistics for AlexNet:
```python
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
```

## 🎯 Future Improvements

- [ ] Implement data augmentation (rotation, flipping, scaling)
- [ ] Add more advanced architectures (ResNet, VGG, EfficientNet)
- [ ] Implement k-fold cross-validation
- [ ] Add Grad-CAM visualization for interpretability
- [ ] Expand dataset with more diverse CT scans
- [ ] Deploy model as web application
- [ ] Add multi-class classification for hemorrhage types
- [ ] Implement ensemble methods

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Aryan Kumar** - [@Aryankr0711](https://github.com/Aryankr0711)

## 🙏 Acknowledgments

- Pre-trained AlexNet weights from PyTorch
- CT scan dataset contributors
- Medical imaging community for research insights

## 📧 Contact

For questions or feedback, please open an issue on GitHub or contact the repository owner.

## ⚠️ Disclaimer

This project is for educational and research purposes only. It should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare professionals for medical decisions.

---

**Note**: This is an academic project demonstrating deep learning applications in medical imaging. The models require further validation and testing before any clinical application.
