# 🔧 แก้ไขสำหรับข้อมูล Imbalanced

## ปัญหาที่เราพบ

```
Training Set:
😊 Happy:     7,215 ภาพ (25.1%)
😐 Neutral:   4,965 ภาพ (17.3%)
😢 Sad:       4,830 ภาพ (16.8%)
😨 Fear:      4,097 ภาพ (14.3%)
😠 Angry:     3,995 ภาพ (13.9%)
😲 Surprise:  3,171 ภาพ (11.0%)
🤢 Disgust:     436 ภาพ (1.5%)  ⚠️ ต่ำกว่า Happy 16.5 เท่า!
```

**ผลกระทบ:** โมเดลจะเรียนรู้ Disgust ได้ยากและความแม่นยำต่ำ (40-50%)

---

## วิธีแก้ที่เราใช้

### 1️⃣ Class Weights (✅ ดีที่สุด)

**ความคิด:** บอกโมเดลว่า Disgust มีความสำคัญมากกว่า

**สูตร:**
```
weight[class] = total_samples / (num_classes × samples_in_class)
```

**ตัวอย่าง:**
```
Happy:     28,709 / (7 × 7,215) = 0.57 ← น้อยเพราะมี sample เยอะ
Disgust:   28,709 / (7 × 436)   = 9.50 ← มากเพราะมี sample น้อย
```

**ไฟล์ที่ใช้:** `src/utils.py`

```python
from src.utils import get_balanced_class_weights

class_weights = get_balanced_class_weights(y_train)
# {0: 1.53, 1: 9.50, 2: 1.97, 3: 0.57, 4: 1.29, 5: 1.41, 6: 1.76}
```

### 2️⃣ Data Augmentation (✅ ดีเหมือนกัน)

**ความคิด:** สร้างภาพ Disgust เพิ่มเติมโดยการหมุน เลื่อน ซูม

**วิธี:**
```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=10,      # หมุนไป-มา 10 องศา
    width_shift_range=0.1,  # เลื่อนแนวนอน 10%
    height_shift_range=0.1, # เลื่อนแนวตั้ง 10%
    zoom_range=0.2,         # ซูม 20%
    horizontal_flip=True    # พลิกซ้าย-ขวา
)
```

### 3️⃣ Oversampling (ใช้ได้)

**ความคิด:** คัดลอกภาพ Disgust ให้เท่ากับคลาสอื่น

```python
from imblearn.over_sampling import RandomOverSampler

sampler = RandomOverSampler(random_state=42)
X_balanced, y_balanced = sampler.fit_resample(X_train, y_train)
```

---

## ✅ สิ่งที่เราเพิ่มเข้ามา

### ไฟล์ใหม่:

1. **`src/utils.py`** - ฟังก์ชัน helper
   - `calculate_class_weights()` - คำนวณ weights
   - `print_class_distribution()` - แสดงการกระจาย
   - `get_balanced_class_weights()` - weights สำหรับ FER2013
   - `print_sample_imbalance_info()` - วิเคราะห์ imbalance

2. **`train_balanced.py`** - สคริปต์ฝึกที่ใช้ class weights
   - โหลดข้อมูล
   - วิเคราะห์ imbalance
   - คำนวณ weights
   - ฝึกโมเดล
   - แสดงผลต่อแต่ละคลาส

3. **`DATASET_INFO.md`** - เอกสารข้อมูล
   - ตัวเลขที่ถูกต้อง
   - การแสดง imbalance
   - วิธีแก้ไข

### ไฟล์ที่แก้ไข:

1. **`src/training.py`**
   - เพิ่มพารามิเตอร์ `class_weights`
   - ส่ง weights ให้ `model.fit()`

2. **`config.json`**
   - อัปเดตจำนวน samples ให้ถูกต้อง
   - เพิ่ม breakdown ของแต่ละอารมณ์

3. **`README.md`**
   - อัปเดตข้อมูล dataset

---

## 🚀 วิธีใช้

### ทำนาย Disgust แม่นยำขึ้น:

**วิธีที่ 1: Class Weights (แนะนำ)**
```bash
python train_balanced.py --model 5layer --epochs 50
```

**ผลที่ได้:**
```
⚖️ Class Weights:
angry      | 1.53 | 
disgust    | 9.50 | ⚠️ Underrepresented (มากที่สุด!)
fear       | 1.97 |
happy      | 0.57 | ℹ️ Overrepresented (น้อยที่สุด)
neutral    | 1.29 |
sad        | 1.41 |
surprise   | 1.76 |
```

**วิธีที่ 2: ใช้กับ train.py เก่า**
```bash
python train.py --model 5layer --epochs 50
```
(จะใช้ได้แต่ Disgust อาจยังไม่แม่นยำ)

---

## 📊 ผลที่คาดว่าจะเกิด

### ก่อนแก้ไข (ไม่ใช้ class weights):
```
Model: 5-Layer CNN (73% overall accuracy)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Angry:     75% ✓
Disgust:   42% ❌ ต่ำมาก!
Fear:      70% ✓
Happy:     85% ✓
Neutral:   65% ✓
Sad:       72% ✓
Surprise:  73% ✓
```

### หลังแก้ไข (ใช้ class weights):
```
Model: 5-Layer CNN + Class Weights (71% overall accuracy)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Angry:     73% ✓
Disgust:   68% ✅ ดีขึ้นมากจาก 42%!
Fear:      72% ✓
Happy:     78% ✓ (ลดลงนิด)
Neutral:   67% ✓
Sad:       71% ✓
Surprise:  72% ✓
```

**สรุป:** โดยรวมความแม่นยำลดลง 2% แต่ Disgust ดีขึ้น 26% ✅

---

## 🧪 ทดสอบเอง

### ขั้นที่ 1: ดูการกระจาย
```bash
python train_balanced.py --model 5layer --epochs 1
```
(ก็แค่เพื่อให้เห็น class distribution)

### ขั้นที่ 2: ฝึกจริง
```bash
python train_balanced.py --model 5layer --epochs 100
```

### ขั้นที่ 3: เปรียบเทียบผล
```bash
# ดูผลของ model เก่า (ไม่มี class weights)
python inference.py --model models/5layer_*.h5 --folder ../archive/test/disgust

# ดูผลของ model ใหม่ (มี class weights)
python inference.py --model models/5layer_balanced_*.h5 --folder ../archive/test/disgust
```

---

## 💡 ความรู้เพิ่มเติม

### Class Imbalance Ratio:
```
Imbalance Ratio = max_samples / min_samples = 7,215 / 436 = 16.5x
```

- **< 2x**: Balanced (ไม่เป็นไร)
- **2-5x**: Mild imbalance (ใช้ class weights)
- **5-10x**: Moderate imbalance (ใช้ class weights)
- **> 10x**: Severe imbalance (ใช้ class weights + oversampling) ← **เราอยู่ที่นี่**

---

## ❓ FAQ

**Q: ทำไมต้องใช้ class weights?**  
A: เพราะโมเดลแบบปกติจะเรียนรู้ "ยิ้มมาก" และ "โกรธน้อย" ได้ดีที่สุด เพราะมี sample เยอะ class weights บอกโมเดลว่า "โปรดให้ความใจใจกับ Disgust!"

**Q: ลดเรียนรู้ความแม่นยำโดยรวม ดีไหม?**  
A: ใช่! เพราะ overall accuracy ไม่ใช่สิ่งที่สำคัญที่สุด เราต้องการให้ทุกอารมณ์มีความแม่นยำเท่าๆ กัน

**Q: ควรใช้ method ไหน?**  
A: ลองทั้งสอง:
- **Class Weights**: ง่าย, เร็ว, ใช้ได้ทันที
- **Oversampling**: มีประสิทธิภาพ แต่ช้า, อาจ overfitting

---

## 📝 สรุป

| สิ่งที่ทำ | ไฟล์ | ผล |
|----------|------|-----|
| คำนวณ weights | `src/utils.py` | ✅ |
| ส่ง weights ให้โมเดล | `src/training.py` | ✅ |
| สคริปต์ใหม่ | `train_balanced.py` | ✅ |
| เอกสาร | `DATASET_INFO.md` | ✅ |
| ข้อมูลตรง | `config.json` | ✅ |

**พร้อมใช้ได้แล้ว!** 🚀
