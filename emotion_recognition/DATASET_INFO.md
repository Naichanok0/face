# 📊 Dataset Information - FER2013

## ข้อมูลที่แท้จริง

### จำนวนภาพรวม
```
Total Images: 35,887 ภาพ
Train: 28,709 ภาพ (82.0%)
Test:  7,178 ภาพ  (18.0%)
```

### Training Set - รายละเอียด

| อารมณ์ | จำนวนภาพ | เปอร์เซ็นต์ |
|--------|---------|-----------|
| 😊 Happy (ยิ้ม) | **7,215** | 25.1% |
| 😐 Neutral (เป็นกลาง) | **4,965** | 17.3% |
| 😢 Sad (เศร้า) | **4,830** | 16.8% |
| 😨 Fear (กลัว) | **4,097** | 14.3% |
| 😠 Angry (โกรธ) | **3,995** | 13.9% |
| 😲 Surprise (ประหลาดใจ) | **3,171** | 11.0% |
| 🤢 Disgust (สมหวัง) | **436** | 1.5% ⚠️ น้อยมาก |
| | **28,709** | 100% |

### Test Set - รายละเอียด

| อารมณ์ | จำนวนภาพ | เปอร์เซ็นต์ |
|--------|---------|-----------|
| 😊 Happy (ยิ้ม) | **1,774** | 24.7% |
| 😐 Neutral (เป็นกลาง) | **1,233** | 17.2% |
| 😢 Sad (เศร้า) | **1,247** | 17.4% |
| 😨 Fear (กลัว) | **1,024** | 14.3% |
| 😠 Angry (โกรธ) | **958** | 13.3% |
| 😲 Surprise (ประหลาดใจ) | **831** | 11.6% |
| 🤢 Disgust (สมหวัง) | **111** | 1.5% ⚠️ น้อยมากก |
| | **7,178** | 100% |

---

## 🔴 ปัญหา: Disgust น้อยมากเกิน!

### ทำไม Disgust มีแค่ 436 ภาพ (1.5%) ในขณะที่ Happy มี 7,215 ภาพ (25.1%)?

**สาเหตุ:**
1. **ตัวข้อมูล FER2013 ไม่สมดุล** - บางอารมณ์มีน้อยกว่า
2. **Disgust หายากในธรรมชาติ** - คนไม่แสดงสำนึก "สมหวัง" บ่อย
3. **ยากในการติดป้ายกำกับ** - คนอาจไม่สามารถแสดง disgust ชัดเจนได้

### ผลกระทบต่อการฝึก:
- ❌ โมเดลจะเรียนรู้ Disgust ได้ยากกว่า
- ❌ ความแม่นยำของ Disgust จะต่ำ (อาจ 40-50% แทน 70%)
- ❌ โมเดลอาจสับสน Disgust กับ Angry หรือ Fear

### วิธีแก้ไข:

**ตัวเลือกที่ 1: ใช้ Data Augmentation** ✅
```python
# เพิ่มภาพ disgust ด้วยการหมุน, เลื่อน, ซูม
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True
)
```

**ตัวเลือกที่ 2: ใช้ Class Weights** ✅
```python
# บอกโมเดลว่า disgust มีความสำคัญมากกว่า
class_weights = {
    0: 1.0,  # angry
    1: 65.6, # disgust (7215/436 ≈ 16.6 เท่า) ✓
    2: 1.0,  # fear
    3: 1.0,  # happy
    4: 1.0,  # neutral
    5: 1.0,  # sad
    6: 1.0   # surprise
}

model.fit(X_train, y_train, class_weight=class_weights)
```

**ตัวเลือกที่ 3: ตัดออก Disgust** ❌
ไม่ค่อยดี เพราะเสียข้อมูลบางอย่าง

**ตัวเลือกที่ 4: ใช้ Oversampling** ✅
```python
from imblearn.over_sampling import RandomOverSampler
sampler = RandomOverSampler(random_state=42)
X_train_balanced, y_train_balanced = sampler.fit_resample(X_train, y_train)
```

---

## 📈 การแก้ไขที่แนะนำ

### ขั้นที่ 1: เพิ่ม Class Weights ใน training.py

```python
# ใน train.py
class_weights = {
    0: len(y_train) / (7 * (y_train == 0).sum()),  # angry
    1: len(y_train) / (7 * (y_train == 1).sum()),  # disgust ← มากเท่าสุด
    2: len(y_train) / (7 * (y_train == 2).sum()),  # fear
    3: len(y_train) / (7 * (y_train == 3).sum()),  # happy
    4: len(y_train) / (7 * (y_train == 4).sum()),  # neutral
    5: len(y_train) / (7 * (y_train == 5).sum()),  # sad
    6: len(y_train) / (7 * (y_train == 6).sum()),  # surprise
}

history = trainer.train_model(
    model=model,
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    epochs=100,
    batch_size=32,
    class_weights=class_weights  # ← เพิ่มบรรทัดนี้
)
```

### ขั้นที่ 2: เพิ่ม Data Augmentation ใน data_loader.py

```python
def augment_images(self, images):
    """เพิ่มจำนวนภาพโดยการแปลงรูป"""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True
    )
    
    augmented_images = []
    for img in images:
        augmented_images.append(img)
        for _ in range(2):  # สร้าง 2 ภาพจากแต่ละภาพ
            augmented = datagen.random_transform(img)
            augmented_images.append(augmented)
    
    return np.array(augmented_images)
```

---

## 📊 ผลที่คาดว่าจะเกิด

### ก่อนแก้ไข:
```
Accuracy: 73% โดยรวม
- Happy: 85% ✓
- Fear:  70% ✓
- Disgust: 45% ❌ ต่ำสุด
```

### หลังแก้ไข (class weights):
```
Accuracy: 72% โดยรวม (ลดลงนิด แต่ balanced มากขึ้น)
- Happy: 80% ✓ (ลดลงนิด)
- Fear:  72% ✓
- Disgust: 68% ✅ ดีขึ้นมาก!
```

---

## 🎯 สิ่งที่ต้องทำ

### เร่าด่วน:
1. ✅ ทำให้ config.json ถูกต้อง (เรียบร้อยแล้ว)
2. ⏳ แก้ไข training.py เพื่อรองรับ class_weights
3. ⏳ แก้ไข data_loader.py เพื่อเพิ่ม data augmentation

---

## 💡 สรุป

> **ข้อมูลของคุณแท้จริงมี:**
> - **Happy**: 7,215 ภาพ (25.1%)
> - **Disgust**: 436 ภาพ (1.5%) ← **ต่ำกว่า 16.5 เท่า!**
> - **รวม**: 35,887 ภาพ
>
> **วิธีแก้:** ใช้ **class_weights** หรือ **data augmentation** เพื่อให้สมดุล
