# Facial Emotion Recognition with CNNs

This project implements facial emotion recognition using Convolutional Neural Networks (CNNs) based on the research paper:

**"An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks"**
by Christian Białek, Andrzej Matiołański, and Michał Grega

## Overview

The project includes implementations of multiple CNN architectures for recognizing seven facial emotions:
- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Dataset

This project uses the **FER2013 dataset** which contains:
- **35,887 grayscale images** (48×48 pixels)
- **7 emotion categories**
- Split into:
  - Training: 28,709 images
  - Test: 7,178 images

**Training Data Breakdown:**
- Angry: 3,995 images
- Disgust: 436 images
- Fear: 4,097 images
- Happy: 7,215 images
- Neutral: 4,965 images
- Sad: 4,830 images
- Surprise: 3,171 images

**Test Data Breakdown:**
- Angry: 958 images
- Disgust: 111 images
- Fear: 1,024 images
- Happy: 1,774 images
- Neutral: 1,233 images
- Sad: 1,247 images
- Surprise: 831 images

The dataset should be organized in the following structure:
```
archive/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

## Project Structure

```
emotion_recognition/
├── data/                    # Data directory
├── models/                  # Trained models and configs
├── notebooks/              # Jupyter notebooks for exploration
├── src/                    # Source code
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── models.py           # CNN model architectures
│   └── training.py         # Training and evaluation utilities
├── train.py                # Main training script
├── inference.py            # Inference and visualization
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

1. **Clone or download the project**

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### Training

Train a model using the training script:

```bash
# Train 5-layer CNN (default)
python train.py --data-path ../archive --model 5layer --epochs 100 --batch-size 32

# Train 6-layer CNN
python train.py --data-path ../archive --model 6layer --epochs 100 --batch-size 32

# Train VGG16 transfer learning model
python train.py --data-path ../archive --model vgg16 --epochs 50 --batch-size 32

# Train ResNet50 transfer learning model
python train.py --data-path ../archive --model resnet50 --epochs 50 --batch-size 32
```

**Arguments:**
- `--data-path`: Path to archive folder containing train/test directories (default: '../archive')
- `--model`: Model architecture choice: '5layer', '6layer', 'vgg16', 'resnet50' (default: '5layer')
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size for training (default: 32)

### Inference

Predict emotions on new images:

```bash
# Predict emotion for a single image
python inference.py --model models/5layer_20240103_120000.h5 --image path/to/image.jpg

# Predict emotions for all images in a folder
python inference.py --model models/5layer_20240103_120000.h5 --folder path/to/image/folder

# Save visualization
python inference.py --model models/5layer_20240103_120000.h5 --image path/to/image.jpg --save output.png
```

## Models

### Custom CNN Architectures

#### 5-Layer CNN (from Table 3 in paper)
- 5 convolutional blocks with batch normalization
- Max pooling and dropout for regularization
- 2 fully connected layers
- Total parameters: ~16.3M
- Expected accuracy: ~73-75% on test set

#### 6-Layer CNN (from Table 5 in paper)
- 6 convolutional blocks with batch normalization
- Global average pooling instead of flatten
- 2 fully connected layers
- Total parameters: ~54.5M
- Expected accuracy: ~75-77% on test set

### Transfer Learning Models

#### VGG16
- Pre-trained ImageNet weights
- Custom emotion classification head
- Fast training with good generalization

#### ResNet50
- Pre-trained ImageNet weights
- Custom emotion classification head
- Better feature extraction capability

## Key Features

1. **Data Preprocessing**
   - Automatic image loading and resizing to 48×48
   - Image normalization to [0, 1] range
   - Grayscale to RGB conversion for transfer learning models

2. **Training Features**
   - Early stopping with best weight restoration
   - Learning rate reduction on plateau
   - Batch normalization for stable training
   - Dropout regularization

3. **Evaluation**
   - Accuracy, Precision, Recall, F1-Score metrics
   - Confusion matrix generation
   - Per-class performance analysis
   - Batch prediction on image folders

4. **Visualization**
   - Predicted emotion display on images
   - Confidence bar charts
   - Training history plots

## Results

Based on the paper's findings:

| Model | Original FER2013 | Filtered FER2013 | Inference Time |
|-------|------------------|-----------------|-----------------|
| 5-Layer CNN | 67.66% | 70.39% | 0.0624s |
| 6-Layer CNN | 69.77% | 74.10% | 0.0625s |
| VGG16 Transfer | 72.02% | 75.39% | 4.8951s |
| ResNet50 Transfer | 73.17% | 76.74% | 7.9508s |

## Code Examples

### Loading and Preprocessing Data
```python
from src.data_loader import FER2013DataLoader

loader = FER2013DataLoader('archive')
dataset = loader.prepare_data()

X_train = dataset['X_train']
y_train = dataset['y_train']
X_test = dataset['X_test']
y_test = dataset['y_test']
```

### Building and Training a Model
```python
from src.models import EmotionRecognitionModels
from src.training import TrainingManager

# Build model
model = EmotionRecognitionModels.build_5layer_cnn()

# Train
trainer = TrainingManager()
history = trainer.train_model(
    model=model,
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    epochs=100,
    batch_size=32
)
```

### Making Predictions
```python
from inference import EmotionPredictor

predictor = EmotionPredictor('models/5layer_model.h5')
result = predictor.predict_emotion('path/to/image.jpg')

print(f"Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## References

The implementation is based on:
- Paper: "An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks"
- Dataset: FER2013 (48×48 grayscale facial images)
- Framework: TensorFlow/Keras

## System Requirements

- Python 3.7+
- TensorFlow 2.14+
- 4GB+ RAM recommended for training
- GPU recommended for faster training

## License

This project is for educational and research purposes based on the referenced research paper.

## Author Notes

This implementation closely follows the architectures and training procedures described in the paper while utilizing modern deep learning frameworks and best practices.
