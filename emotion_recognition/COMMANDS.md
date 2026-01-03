# 📋 คำสั่งทั้งหมด - Emotion Recognition System

---

## 🚀 **1. การเตรียมตัว (Setup)**

### ติดตั้ง Dependencies
```bash
pip install -r requirements.txt
```

### ตรวจสอบ Python Version
```bash
python --version
```

### ตรวจสอบ GPU (Optional)
```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## 📊 **2. โหลดและวิเคราะห์ Data**

### ดูข้อมูลจำนวน Emotion
```bash
python -c "
from src.data_loader import FER2013DataLoader

loader = FER2013DataLoader('../archive')
dataset = loader.prepare_data()

print('Training data:', dataset['X_train'].shape)
print('Test data:', dataset['X_test'].shape)
"
```

### ดูการกระจาย Class
```bash
python -c "
from src.utils import print_class_distribution
import numpy as np

# Load data
from src.data_loader import FER2013DataLoader
loader = FER2013DataLoader('../archive')
dataset = loader.prepare_data()

print_class_distribution(dataset['y_train'])
"
```

### ดูข้อมูล Imbalance
```bash
python -c "
from src.utils import print_sample_imbalance_info
import numpy as np

from src.data_loader import FER2013DataLoader
loader = FER2013DataLoader('../archive')
dataset = loader.prepare_data()

print_sample_imbalance_info(dataset['y_train'])
"
```

---

## 🧠 **3. สร้างโมเดล (Model Building)**

### ดูข้อมูลโมเดลทั้งหมด
```bash
python -c "
from src.models import EmotionRecognitionModels

models = {
    '5layer': EmotionRecognitionModels.build_5layer_cnn,
    '6layer': EmotionRecognitionModels.build_6layer_cnn,
    'vgg16': EmotionRecognitionModels.build_vgg16_transfer_learning,
    'resnet50': EmotionRecognitionModels.build_resnet50_transfer_learning,
}

for name, builder in models.items():
    model = builder()
    print(f'{name:10s} - {model.count_params():>12,} parameters')
"
```

### ดูโครงสร้างโมเดล 5-Layer
```bash
python -c "
from src.models import EmotionRecognitionModels

model = EmotionRecognitionModels.build_5layer_cnn()
model.summary()
"
```

### ดูโครงสร้างโมเดล 6-Layer
```bash
python -c "
from src.models import EmotionRecognitionModels

model = EmotionRecognitionModels.build_6layer_cnn()
model.summary()
"
```

### ดูโครงสร้างโมเดล VGG16
```bash
python -c "
from src.models import EmotionRecognitionModels

model = EmotionRecognitionModels.build_vgg16_transfer_learning()
model.summary()
"
```

### ดูโครงสร้างโมเดล ResNet50
```bash
python -c "
from src.models import EmotionRecognitionModels

model = EmotionRecognitionModels.build_resnet50_transfer_learning()
model.summary()
"
```

---

## 🎓 **4. การเทรน (Training)**

### เทรนแบบปกติ

#### เทรน 5-Layer CNN (100 epochs)
```bash
python train.py --model 5layer --epochs 100 --batch-size 64
```

#### เทรน 6-Layer CNN (100 epochs)
```bash
python train.py --model 6layer --epochs 100 --batch-size 64
```

#### เทรน VGG16 Transfer Learning (50 epochs)
```bash
python train.py --model vgg16 --epochs 50 --batch-size 64
```

#### เทรน ResNet50 Transfer Learning (50 epochs)
```bash
python train.py --model resnet50 --epochs 50 --batch-size 64
```

#### เทรน Quick Test (5 epochs)
```bash
python train.py --model 5layer --epochs 5 --batch-size 64
```

### เทรนแบบ Balanced (ด้วย Class Weights) ⭐

#### เทรน 5-Layer CNN ด้วย Class Weights
```bash
python train_balanced.py --model 5layer --epochs 100 --batch-size 64
```

#### เทรน 6-Layer CNN ด้วย Class Weights
```bash
python train_balanced.py --model 6layer --epochs 100 --batch-size 64
```

#### เทรน VGG16 ด้วย Class Weights
```bash
python train_balanced.py --model vgg16 --epochs 50 --batch-size 64
```

#### เทรน ResNet50 ด้วย Class Weights
```bash
python train_balanced.py --model resnet50 --epochs 50 --batch-size 64
```

#### เทรน Quick Balanced Test (5 epochs)
```bash
python train_balanced.py --model 5layer --epochs 5 --batch-size 64
```

### ตัวเลือกเทรนทั้งหมด
```bash
python train.py --help
# หรือ
python train_balanced.py --help
```

---

## 🎯 **5. ทำนายผล (Inference)**

### ทำนายรูปภาพเดี่ยว
```bash
python inference.py --model models/5layer_best.h5 --image path/to/image.jpg
```

### ทำนายจาก Folder
```bash
python inference.py --model models/5layer_best.h5 --image path/to/folder
```

### ทำนายพร้อมแสดงความเชื่อมั่น
```bash
python inference.py --model models/5layer_best.h5 --image path/to/image.jpg --confidence
```

### ทำนายและบันทึกผลลัพธ์
```bash
python inference.py --model models/5layer_best.h5 --image path/to/image.jpg --save results.json
```

### ดูตัวเลือก Inference ทั้งหมด
```bash
python inference.py --help
```

---

## 🧪 **6. การทดสอบ (Testing)**

### เทสระบบทั้งหมด (All Tests)
```bash
python test_system.py
```

### เทสเฉพาะส่วน Data Loading
```bash
python -c "
from src.data_loader import FER2013DataLoader

loader = FER2013DataLoader('../archive')
dataset = loader.prepare_data()

print('✅ Data loaded successfully!')
print(f'   Training: {len(dataset[\"X_train\"])} samples')
print(f'   Test: {len(dataset[\"X_test\"])} samples')
"
```

### เทสเฉพาะส่วน Models
```bash
python -c "
from src.models import EmotionRecognitionModels

models = ['5layer', '6layer', 'vgg16', 'resnet50']
for name in models:
    if name == '5layer':
        model = EmotionRecognitionModels.build_5layer_cnn()
    elif name == '6layer':
        model = EmotionRecognitionModels.build_6layer_cnn()
    elif name == 'vgg16':
        model = EmotionRecognitionModels.build_vgg16_transfer_learning()
    else:
        model = EmotionRecognitionModels.build_resnet50_transfer_learning()
    
    print(f'✅ {name:10s} - {model.count_params():,} params')
"
```

### เทส Metrics Calculation
```bash
python -c "
from src.training import ModelEvaluator
import numpy as np

evaluator = ModelEvaluator()

# Mock data
y_true = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1, 2])
y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 0, 0, 2])

metrics = evaluator.compute_metrics(y_true, y_pred)

print(f'✅ Accuracy:  {metrics[\"accuracy\"]:.3f}')
print(f'✅ Precision: {metrics[\"precision\"]:.3f}')
print(f'✅ Recall:    {metrics[\"recall\"]:.3f}')
print(f'✅ F1-Score:  {metrics[\"f1_score\"]:.3f}')
"
```

---

## 📈 **7. วิเคราะห์และแสดงผล (Analysis & Visualization)**

### ดูข้อมูล Config
```bash
python -c "
import json

with open('config.json', 'r') as f:
    config = json.load(f)

print(json.dumps(config, indent=2, ensure_ascii=False))
"
```

### ดูสถิติ Class Distribution
```bash
python -c "
import json

with open('config.json', 'r') as f:
    config = json.load(f)

emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
train_stats = config['dataset']['train_split']

print('Training samples by emotion:')
total = 0
for emotion, count in train_stats.items():
    pct = (count / sum(train_stats.values())) * 100
    print(f'  {emotion:12s}: {count:5d} ({pct:5.1f}%)')
    total += count
print(f'  Total        : {total:5d}')
"
```

### ดูข้อมูล Imbalance Ratio
```bash
python -c "
import json

with open('config.json', 'r') as f:
    config = json.load(f)

train_stats = config['dataset']['train_split']
max_samples = max(train_stats.values())
min_samples = min(train_stats.values())

ratio = max_samples / min_samples

print(f'Max class samples: {max_samples}')
print(f'Min class samples: {min_samples}')
print(f'Imbalance ratio: {ratio:.1f}x')

if ratio > 10:
    print('⚠️  SEVERE imbalance detected!')
    print('💡 Recommendation: Use train_balanced.py with class weights')
"
```

---

## 🔧 **8. Utility Commands**

### ดูเวอร์ชันของ Libraries
```bash
python -c "
import tensorflow as tf
import opencv as cv2
import numpy as np
import sklearn
import matplotlib
import pandas as pd

print(f'TensorFlow: {tf.__version__}')
print(f'OpenCV: {cv2.__version__}')
print(f'NumPy: {np.__version__}')
print(f'Scikit-learn: {sklearn.__version__}')
print(f'Matplotlib: {matplotlib.__version__}')
print(f'Pandas: {pd.__version__}')
"
```

### ดูโฟลเดอร์โมเดล
```bash
# Windows PowerShell
Get-ChildItem -Path models\ | Select-Object Name, Length, LastWriteTime

# หรือ Linux/Mac
ls -lah models/
```

### นับจำนวนไฟล์ต่อ Emotion
```bash
# Windows PowerShell
$emotions = @("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
foreach ($emotion in $emotions) {
    $count = (Get-ChildItem -Path "..\archive\train\$emotion" -File | Measure-Object).Count
    Write-Host "$emotion : $count"
}

# Linux/Mac
for emotion in angry disgust fear happy neutral sad surprise; do
    count=$(ls ../archive/train/$emotion | wc -l)
    echo "$emotion: $count"
done
```

---

## 📚 **9. ดูเอกสาร (Documentation)**

### ดูความเป็นจริงทั้งหมด
```bash
# ดูไฟล์ README
cat README.md

# ดูไฟล์ QUICKSTART
cat QUICKSTART.md

# ดูไฟล์ DATASET_INFO
cat DATASET_INFO.md

# ดูไฟล์ IMBALANCE_FIX
cat IMBALANCE_FIX.md
```

### ดูโปรเจ็ค Structure
```bash
# Windows PowerShell
tree /L

# Linux/Mac
tree
```

### ดูไฟล์ที่มีอยู่
```bash
# Windows PowerShell
Get-ChildItem -Recurse -Include "*.py" | Select-Object FullName

# Linux/Mac
find . -name "*.py" -type f
```

---

## 🎬 **10. Workflow แบบเสริมหลัก (Typical Workflow)**

### ขั้นตอน 1: ตรวจสอบ Data
```bash
python -c "
from src.utils import print_class_distribution, print_sample_imbalance_info
from src.data_loader import FER2013DataLoader

loader = FER2013DataLoader('../archive')
dataset = loader.prepare_data()

print('=== CLASS DISTRIBUTION ===')
print_class_distribution(dataset['y_train'])

print('\n=== IMBALANCE INFO ===')
print_sample_imbalance_info(dataset['y_train'])
"
```

### ขั้นตอน 2: เทรนโมเดล (Balanced)
```bash
python train_balanced.py --model 5layer --epochs 100 --batch-size 64
```

### ขั้นตอน 3: ทำนายผล
```bash
python inference.py --model models/5layer_best.h5 --image path/to/test/image.jpg
```

### ขั้นตอน 4: ประเมินผล (ถ้ามีโมเดล)
```bash
python -c "
from src.training import TrainingManager
import json

manager = TrainingManager()

# Load model
model = manager.load_model('models/5layer_best.h5')

# Evaluate
history = json.load(open('training_history.json'))
print('Training History:')
print(json.dumps(history, indent=2))
"
```

---

## 🐛 **11. Debug & Troubleshooting**

### ตรวจสอบ Path
```bash
python -c "
import os
print('Current directory:', os.getcwd())
print('Files in archive:', os.listdir('../archive') if os.path.exists('../archive') else 'Not found')
"
```

### ตรวจสอบ Memory Usage
```bash
python -c "
import psutil
import os

process = psutil.Process(os.getpid())
mem = process.memory_info().rss / 1024 / 1024
print(f'Current memory usage: {mem:.2f} MB')
"
```

### ตรวจสอบ TensorFlow
```bash
python -c "
import tensorflow as tf

print(f'TensorFlow version: {tf.__version__}')
print(f'GPU available: {tf.test.is_built_with_cuda()}')
print(f'Physical GPUs: {len(tf.config.list_physical_devices(\"GPU\"))}')
"
```

### ล้าง Cache
```bash
# Windows PowerShell
Remove-Item -Path "__pycache__" -Recurse -Force
Remove-Item -Path ".pytest_cache" -Recurse -Force

# Linux/Mac
find . -type d -name __pycache__ -exec rm -rf {} +
find . -type d -name .pytest_cache -exec rm -rf {} +
```

---

## 📝 **Quick Reference**

| สิ่งที่ต้องการ | คำสั่ง |
|-----------|--------|
| ดู Data | `python -c "from src.data_loader import FER2013DataLoader; ..."` |
| ดู Models | `python -c "from src.models import EmotionRecognitionModels; ..."` |
| เทรน Normal | `python train.py --model 5layer --epochs 100` |
| เทรน Balanced | `python train_balanced.py --model 5layer --epochs 100` |
| ทำนาย | `python inference.py --model models/5layer_best.h5 --image image.jpg` |
| เทสระบบ | `python test_system.py` |
| ดู Class Distribution | `python -c "from src.utils import print_class_distribution; ..."` |
| ดู Imbalance | `python -c "from src.utils import print_sample_imbalance_info; ..."` |
| ดู Config | `python -c "import json; print(json.dumps(json.load(open('config.json')), indent=2))"` |
| ดู Docs | `cat README.md` |

---

**เรียบร้อย! ใช้คำสั่งไหนดีเลยครับ 🚀**
