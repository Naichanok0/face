# Getting Started Checklist

## ✅ Pre-Training Checklist

### 1. Environment Setup
- [ ] Python 3.7+ installed
- [ ] pip package manager available
- [ ] Virtual environment created (optional but recommended)
  ```bash
  python -m venv venv
  # On Windows:
  venv\Scripts\activate
  # On Linux/Mac:
  source venv/bin/activate
  ```

### 2. Dependencies Installation
- [ ] All requirements installed
  ```bash
  pip install -r requirements.txt
  ```
- [ ] TensorFlow installation verified
  ```bash
  python -c "import tensorflow; print(tensorflow.__version__)"
  ```
- [ ] Other libraries verified
  ```bash
  python -c "import numpy, cv2, matplotlib, sklearn; print('All imports successful!')"
  ```

### 3. Data Preparation
- [ ] FER2013 dataset downloaded
- [ ] Archive folder structure verified:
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
- [ ] Sample image files checked (at least a few images per emotion)

### 4. Directory Setup
- [ ] `models/` folder exists or will be created automatically
- [ ] `notebooks/` folder contains `exploration.ipynb`
- [ ] `src/` folder contains all Python modules
- [ ] Current working directory is `emotion_recognition/`

---

## 🚀 Training Checklist

### Choose Your Model
- [ ] **Option A: 5-Layer CNN** (Fast, Good accuracy)
  ```bash
  python train.py --model 5layer --epochs 50
  ```
  - ✅ Fastest inference (0.06s per image)
  - ✅ ~70% accuracy
  - ✅ 16.3M parameters

- [ ] **Option B: 6-Layer CNN** (Better, Slightly slower)
  ```bash
  python train.py --model 6layer --epochs 50
  ```
  - ✅ Best custom model (75%+ accuracy)
  - ✅ Still fast inference (0.06s per image)
  - ✅ 54.5M parameters

- [ ] **Option C: VGG16 Transfer** (High accuracy, Slower)
  ```bash
  python train.py --model vgg16 --epochs 30
  ```
  - ✅ Very good accuracy (75%+)
  - ⚠️ Slower inference (4.9s per image)
  - ⚠️ First run downloads ImageNet weights

- [ ] **Option D: ResNet50 Transfer** (Best accuracy, Slowest)
  ```bash
  python train.py --model resnet50 --epochs 30
  ```
  - ✅ Best accuracy (76%+)
  - ⚠️ Slowest inference (7.9s per image)
  - ⚠️ First run downloads ImageNet weights

### Start Training
- [ ] Run selected command
- [ ] Monitor console output for:
  - Dataset loading progress
  - Training accuracy increasing
  - Validation accuracy shown each epoch
  - No errors or warnings (warnings are OK)
- [ ] Training completes successfully
- [ ] Model saved to `models/` folder with timestamp

### Monitor Training
- [ ] Accuracy improving over epochs (should go up)
- [ ] Loss decreasing over epochs (should go down)
- [ ] Validation accuracy similar to training (not overfitting)
- [ ] Training time reasonable for your hardware
- [ ] No out-of-memory errors

---

## 🔍 Inference Checklist

### Single Image Prediction
- [ ] Have a test image ready (supports .jpg, .png)
- [ ] Run inference command
  ```bash
  python inference.py --model models/5layer_YYYYMMDD_HHMMSS.h5 --image /path/to/image.jpg
  ```
- [ ] Get emotion prediction with confidence
- [ ] Review predicted emotion seems reasonable

### Batch Prediction
- [ ] Have a folder with multiple images
- [ ] Run batch prediction
  ```bash
  python inference.py --model models/5layer_YYYYMMDD_HHMMSS.h5 --folder /path/to/images
  ```
- [ ] All images processed successfully
- [ ] Summary shows emotion distribution

### Visualization
- [ ] Generate visualization
  ```bash
  python inference.py --model models/5layer_YYYYMMDD_HHMMSS.h5 --image photo.jpg --save output.png
  ```
- [ ] View generated PNG with:
  - Original image
  - Predicted emotion label
  - Confidence bar chart
  - All emotion probabilities

---

## 📊 Evaluation Checklist

### Review Training Results
- [ ] Open saved model directory
- [ ] Find model files with timestamp
- [ ] Find corresponding config JSON with metrics
- [ ] Review test accuracy (should be 70%+)
- [ ] Review precision, recall, F1 scores

### Analyze with Jupyter
- [ ] Start Jupyter
  ```bash
  jupyter notebook
  ```
- [ ] Open `notebooks/exploration.ipynb`
- [ ] Run data loading cells
- [ ] Run visualization cells
- [ ] Generate confusion matrix
- [ ] Analyze per-class metrics
- [ ] Generate prediction examples

### Manual Testing
- [ ] Test on happy face (should work well)
- [ ] Test on angry face (should work well)
- [ ] Test on neutral face (might be harder)
- [ ] Test on low quality image (check robustness)
- [ ] Test on non-face image (should detect incorrectly)

---

## 🔧 Troubleshooting Checklist

### If Training is Slow
- [ ] Check if using GPU
  ```bash
  python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
  ```
- [ ] Reduce batch size: `--batch-size 16`
- [ ] Reduce epochs: `--epochs 20`
- [ ] Use simpler model: `--model 5layer`

### If Getting Out of Memory Error
- [ ] Reduce batch size: `--batch-size 8`
- [ ] Reduce epochs: `--epochs 50`
- [ ] Use smaller model: `--model 5layer`
- [ ] Close other applications

### If Model Accuracy is Low
- [ ] Train for more epochs
- [ ] Check data directory structure
- [ ] Ensure images are loading correctly
- [ ] Try different model: `--model 6layer`
- [ ] Check console for loading errors

### If Images Not Found
- [ ] Verify archive path: `../archive`
- [ ] Check folder structure with correct emotion names
- [ ] Ensure images are .jpg files
- [ ] Check file permissions (should be readable)

---

## 🎓 Learning Checklist

### Understand the Paper
- [ ] Read `PAPER_SUMMARY.md`
- [ ] Understand emotion categories (7 emotions)
- [ ] Review CNN architectures (5-layer vs 6-layer)
- [ ] Check results table for expected accuracy
- [ ] Learn about data augmentation techniques

### Explore the Code
- [ ] Review `src/data_loader.py` - Data handling
- [ ] Review `src/models.py` - Model definitions
- [ ] Review `src/training.py` - Training pipeline
- [ ] Review `inference.py` - Prediction logic
- [ ] Understand module organization

### Run Examples
- [ ] Follow QUICKSTART.md step by step
- [ ] Run all Jupyter notebook cells
- [ ] Execute training script with different options
- [ ] Test inference on multiple images
- [ ] Generate visualizations

### Customize the Project
- [ ] Modify hyperparameters in train.py
- [ ] Add new augmentation techniques
- [ ] Implement custom metrics
- [ ] Add different architectures
- [ ] Create custom visualization functions

---

## 🚢 Deployment Checklist

### Before Deployment
- [ ] Model trained and saved
- [ ] Accuracy meets requirements (>70%)
- [ ] Tested on various images
- [ ] Inference time acceptable
- [ ] All dependencies documented

### Package for Deployment
- [ ] Copy trained model to deployment folder
- [ ] Copy inference.py
- [ ] Copy src/ directory
- [ ] Include requirements.txt
- [ ] Create README for deployment

### Test Deployment
- [ ] Install dependencies in clean environment
- [ ] Load and test model
- [ ] Run inference on sample image
- [ ] Verify output format
- [ ] Check error handling

### Production Considerations
- [ ] Add error handling for corrupted images
- [ ] Implement input validation
- [ ] Add logging for predictions
- [ ] Consider batch processing efficiency
- [ ] Plan for model updates

---

## 📋 Final Verification

Before considering complete:
- [ ] All dependencies installed
- [ ] Data prepared and accessible
- [ ] Model trained successfully
- [ ] Training metrics saved
- [ ] Inference working on test images
- [ ] Jupyter notebook executable
- [ ] Documentation reviewed
- [ ] Code understood
- [ ] Ready to extend or deploy

---

## 🎉 Success Criteria

You've successfully set up the project when:

✅ First training command runs without errors  
✅ Model accuracy is 70% or higher  
✅ Can make predictions on new images  
✅ Jupyter notebook runs all cells  
✅ Generated visualizations look good  
✅ Can understand and modify the code  

---

## 📞 Quick Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py --model 5layer --epochs 50

# Predict on image
python inference.py --model models/5layer_*.h5 --image photo.jpg

# Interactive exploration
jupyter notebook notebooks/exploration.ipynb
```

---

**Good luck! 🎓**

Remember: Start small, test often, and gradually increase complexity.
