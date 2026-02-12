# Pneumonia Detection using Deep Learning

A deep learning project that detects pneumonia from chest X-ray images using transfer learning with DenseNet121.

## Project Overview

This project implements a binary classification model to detect pneumonia in chest X-ray images. It uses a pre-trained DenseNet121 model from ImageNet, fine-tuned on the chest X-ray dataset to achieve high accuracy in pneumonia detection.

## Dataset

**Dataset:** Chest X-Ray Images (Pneumonia)
- **Kaggle Link:** [Chest X-Ray Images (Pneumonia) - Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Source:** chest-xray-pneumonia directory
- **Structure:**
  - `train/`: Training images (NORMAL and PNEUMONIA subdirectories)
  - `val/`: Validation images (NORMAL and PNEUMONIA subdirectories)
  - `test/`: Test images (NORMAL and PNEUMONIA subdirectories)
- **Image Size:** 224 × 224 pixels
- **Classes:** 2 (NORMAL, PNEUMONIA)

## Model Architecture

**Base Model:** DenseNet121 (pre-trained on ImageNet)
- Input shape: (224, 224, 3)
- Global Average Pooling
- Dense layer (256 units, ReLU activation)
- Dropout (0.5)
- Output layer (1 unit, Sigmoid activation for binary classification)

**Training Strategy:**
1. **Initial Training (10 epochs):** Freeze base model layers, train only top layers
2. **Fine-Tuning (5 epochs):** Unfreeze last 20 layers of DenseNet121 and continue training with lower learning rate

## Features

- **Data Augmentation:** Rotation, zoom, horizontal flip, and shear transformations
- **Class Weight Balancing:** Handles class imbalance in training data
- **Grad-CAM Visualization:** Visualizes model predictions with attention maps
- **Comprehensive Evaluation:** Confusion matrix and detailed classification report

## Requirements

```
tensorflow
keras
numpy
matplotlib
seaborn
scikit-learn
opencv-cv2
```

## Installation

1. Extract the dataset:
   ```bash
   Expand-Archive chest-xray-pneumonia.zip
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Or with a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

Run the Jupyter notebook:
```bash
jupyter notebook Pneumonia_Detection.ipynb
```

**Notebook Sections:**
1. **Import Libraries** - Load required packages
2. **Dataset Paths** - Configure data directories and image parameters
3. **Data Augmentation** - Create training and validation data generators
4. **Handle Class Imbalance** - Compute class weights for balanced training
5. **Build Model** - Construct DenseNet121 transfer learning model
6. **Train Model** - Train for 10 epochs with class weights
7. **Fine-Tuning** - Unfreeze layers and train for 5 more epochs
8. **Evaluate Model** - Compute test accuracy
9. **Confusion Matrix + Report** - Visualize and analyze results
10. **Grad-CAM** - Generate activation maps for interpretability
11. **Save Model** - Export trained model as `pneumonia_detection_model.h5`

## Hyperparameters

- **Image Size:** 224 × 224
- **Batch Size:** 32
- **Initial Learning Rate:** 0.0001 (Adam optimizer)
- **Fine-tuning Learning Rate:** 1e-5 (Adam optimizer)
- **Initial Epochs:** 10
- **Fine-tuning Epochs:** 5
- **Dropout Rate:** 0.5

## Key Techniques

1. **Transfer Learning:** Leverages pre-trained DenseNet121 weights
2. **Data Augmentation:** Improves model generalization
3. **Class Weight Balancing:** Addresses dataset imbalance
4. **Fine-tuning:** Adapts pre-trained features to medical imaging
5. **Grad-CAM:** Provides model interpretability for clinical validation

## Output Files

- `pneumonia_detection_model.h5` - Trained model saved in H5 format

## Results

The model is evaluated on the test set with:
- Test accuracy
- Confusion matrix
- Precision, recall, and F1-score per class
- Grad-CAM visualizations showing model attention regions

## Future Enhancements

- Implement ensemble methods
- Add uncertainty quantification
- Deploy as web application
- Test on external datasets
- Implement 3D CNN for improved spatial learning

## License

This project uses the publicly available Chest X-Ray Images (Pneumonia) dataset.

## References

- DenseNet: [Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993)
- Grad-CAM: [Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02055)
- Chest X-Ray Dataset: Available on Kaggle and GitHub
