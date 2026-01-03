# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Prepare Your Data

Ensure your FER2013 dataset is organized as follows:

```
../archive/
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

## Step 3: Train a Model

### Option A: Train 5-Layer CNN (Recommended for quick start)

```bash
python train.py --model 5layer --epochs 50 --batch-size 32
```

Expected results:
- Training time: ~2-3 minutes per epoch (on GPU)
- Accuracy: ~73-75%

### Option B: Train 6-Layer CNN (Better accuracy, slower)

```bash
python train.py --model 6layer --epochs 50 --batch-size 32
```

Expected results:
- Training time: ~3-4 minutes per epoch (on GPU)
- Accuracy: ~75-77%

### Option C: Train Transfer Learning Model (VGG16)

```bash
python train.py --model vgg16 --epochs 30 --batch-size 32
```

## Step 4: Test on a Single Image

```bash
python inference.py --model models/5layer_YYYYMMDD_HHMMSS.h5 --image path/to/image.jpg
```

## Step 5: Batch Predict on Folder

```bash
python inference.py --model models/5layer_YYYYMMDD_HHMMSS.h5 --folder path/to/images
```

## Step 6: Interactive Exploration (Jupyter)

```bash
jupyter notebook notebooks/exploration.ipynb
```

## Common Commands

### View Model Summary

```python
from src.models import EmotionRecognitionModels

model = EmotionRecognitionModels.build_5layer_cnn()
print(model.summary())
```

### Load and Use Trained Model

```python
from src.training import TrainingManager
from src.data_loader import FER2013DataLoader

trainer = TrainingManager()
model = trainer.load_model('models/5layer_20240103_120000.h5')

loader = FER2013DataLoader('../archive')
dataset = loader.prepare_data()

loss, accuracy = model.evaluate(dataset['X_test'], dataset['y_test'])
print(f"Accuracy: {accuracy:.4f}")
```

### Make Predictions

```python
from inference import EmotionPredictor

predictor = EmotionPredictor('models/5layer_20240103_120000.h5')
result = predictor.predict_emotion('image.jpg')
print(f"Emotion: {result['emotion']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Troubleshooting

### Issue: "No module named tensorflow"
**Solution**: Install TensorFlow
```bash
pip install tensorflow==2.14.0
```

### Issue: "Folder not found: archive"
**Solution**: Ensure the archive folder is in the correct location or specify the correct path:
```bash
python train.py --data-path /path/to/archive --model 5layer
```

### Issue: Out of memory (OOM) error
**Solution**: Reduce batch size
```bash
python train.py --batch-size 16 --model 5layer
```

### Issue: Slow training on CPU
**Solution**: Install GPU drivers for CUDA support or reduce number of epochs
```bash
pip install tensorflow[and-cuda]
```

## Project Structure

```
emotion_recognition/
├── src/
│   ├── data_loader.py      # Data loading utilities
│   ├── models.py           # Model architectures
│   └── training.py         # Training and evaluation
├── notebooks/
│   └── exploration.ipynb   # Interactive notebook
├── models/                 # Trained models saved here
├── train.py               # Main training script
├── inference.py           # Prediction script
├── README.md              # Full documentation
└── requirements.txt       # Dependencies
```

## Next Steps

1. **Train your first model**: Start with 5-layer CNN for fast results
2. **Explore the notebook**: Use `exploration.ipynb` for interactive learning
3. **Experiment**: Try different architectures and hyperparameters
4. **Evaluate**: Check metrics on your dataset
5. **Deploy**: Use `inference.py` for predictions on new images

## Resources

- **Research Paper**: "An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks"
- **Dataset**: FER2013 (Facial Expression Recognition 2013)
- **Framework**: TensorFlow/Keras

## Support

For issues or questions, refer to:
- `README.md` - Full documentation
- `notebooks/exploration.ipynb` - Working examples
- Source code comments in `src/` directory

---

**Happy training! 🚀**
