# Deep Fake Detection Models

A comprehensive deep learning project that implements and compares three different neural network architectures for detecting deep fake videos.

## Overview

This project implements three different deep learning models for deep fake video detection:

1. **CNN Architecture** - A baseline convolutional neural network
2. **ResNeXt + LSTM** - A hybrid model combining ResNeXt-50 with LSTM layers  
3. **EfficientNet + GRU** - An efficient model using EfficientNet-B0 with GRU layers

## Dataset

### Download Links
- **Celeb-real Dataset**: [Download Link for Celeb_real_face_only](https://drive.google.com/drive/folders/1M-53_UpeaNONY8958UURxfSTM5YSPYwj?usp=drive_link)
- **Celeb-fake Dataset**: [Download Link for Celeb_fake_face_only](https://drive.google.com/drive/folders/1ck9cbPMrbnInL68P9P6uDfEKvyMbS0IC?usp=drive_link)

### Dataset Information
- **Source**: Celeb-real and Celeb-fake face datasets
- **Total Videos**: 1,168 videos
- **Average Frames per Video**: ~148 frames
- **Resolution**: Processed to 112x112 pixels
- **Sequence Length**: 15 frames per video for training

### Data Distribution
- **Training Set**: 934 videos (80%)
  - Real: 475 videos
  - Fake: 459 videos
- **Test Set**: 234 videos (20%)
  - Real: 113 videos
  - Fake: 121 videos

## Model Architectures

### Model 1: CNN Architecture
**Purpose**: Baseline model to establish performance benchmarks

**Architecture**:
- 6 convolutional layers with increasing filters (32→32→64→64→128→128)
- 4 fully connected layers (12800→584→128→32→2)
- Dropout (0.3) for regularization
- Treats video classification as image classification

### Model 2: ResNeXt + LSTM
**Purpose**: Advanced model combining CNN feature extraction with temporal modeling

**Architecture**:
- **Backbone**: ResNeXt-50 32x4d (pre-trained on ImageNet)
  - 50-layer deep network with 25M parameters
- **LSTM Layer**: 1 layer with 2048 hidden units
- **Fully Connected**: 2048→512→2
- Uses transfer learning for computational efficiency

### Model 3: EfficientNet + GRU
**Purpose**: Most efficient model with optimal performance-to-computation ratio

**Architecture**:
- **Backbone**: EfficientNet-B0 (pre-trained on ImageNet)
  - 5.3M parameters (significant reduction from ResNeXt)
- **GRU Layers**: 2 layers with 1280 hidden units (bidirectional)
- **Fully Connected**: 1280→256→128→2
- Novel compound scaling method for optimal performance

## Installation

```bash
pip install -r requirements.txt
```

### Required Packages
```
torch
torchvision
opencv-python
numpy
pandas
matplotlib
seaborn
scikit-learn
tqdm
face_recognition
```

## Usage

1. **Prepare Data**: Place Celeb_real_face_only and Celeb_fake_face_only folders in your data directory
2. **Update Paths**: Modify data paths in the notebook
3. **Run Training**: Execute `modelTraining.ipynb` sequentially

## Results

| Model | Accuracy | True Positive | False Positive | False Negative | True Negative |
|-------|----------|---------------|----------------|----------------|---------------|
| CNN | 54.70% | 110 | 11 | 95 | 18 |
| ResNeXt + LSTM | 88.89% | 106 | 15 | 11 | 102 |
| EfficientNet + GRU | 86.32% | 109 | 12 | 20 | 93 |

### Key Findings
- **ResNeXt + LSTM** achieved the highest accuracy (88.89%)
- **EfficientNet + GRU** provided the best balance of performance and efficiency
- Transfer learning significantly improved performance over training from scratch

## Project Structure

```
deep-fake-detection-models/
├── README.md                    # Project documentation
├── modelTraining.ipynb          # Main training notebook
├── requirements.txt             # Python dependencies
├── Gobal_metadata.csv          # Dataset metadata
└── [Trained model files]       # Saved model checkpoints
```

## Technical Details

### Data Preprocessing
- Frame extraction: 15 frames per video
- Image resizing: 112x112 pixels
- Normalization: ImageNet mean and std values
- Augmentation: Random rotation, Gaussian blur (training only)

### Training Configuration
- Batch Size: 16
- Optimizer: Adam
- Loss Function: CrossEntropyLoss
- Device: CUDA (if available), CPU fallback

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

---

**Note**: This project is for research and educational purposes. The models are trained on specific datasets and may not generalize to all types of deep fake videos. 