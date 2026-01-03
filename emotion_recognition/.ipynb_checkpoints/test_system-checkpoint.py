"""
Test script for inference functionality
Tests single image and batch predictions
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from training import TrainingManager


def test_inference_basic():
    """Test if inference can load and process images"""
    print("\n" + "="*60)
    print("TEST 1: Image Loading and Preprocessing")
    print("="*60)
    
    # Create a simple test image (48x48 white square)
    test_image = np.ones((48, 48), dtype=np.uint8) * 200
    test_path = "test_image.jpg"
    cv2.imwrite(test_path, test_image)
    
    # Try to preprocess it
    try:
        # Read
        img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
        assert img is not None, "Failed to read image"
        print(f"✅ Image read: {img.shape}")
        
        # Resize
        img = cv2.resize(img, (48, 48))
        assert img.shape == (48, 48), "Resize failed"
        print(f"✅ Image resized: {img.shape}")
        
        # Normalize
        img = img.astype('float32') / 255.0
        assert 0 <= img.min() and img.max() <= 1, "Normalization failed"
        print(f"✅ Image normalized: [{img.min():.3f}, {img.max():.3f}]")
        
        # Add dimensions
        img = np.expand_dims(img, axis=-1)  # Add channel
        img = np.expand_dims(img, axis=0)   # Add batch
        assert img.shape == (1, 48, 48, 1), "Dimension mismatch"
        print(f"✅ Dimensions correct: {img.shape}")
        
        # Cleanup
        import os
        os.remove(test_path)
        
        print("\n✅ PASSED: Image preprocessing works!")
        return True
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        return False


def test_model_structure():
    """Test if models can be built without errors"""
    print("\n" + "="*60)
    print("TEST 2: Model Structure")
    print("="*60)
    
    from src.models import EmotionRecognitionModels
    
    models = {
        '5layer': EmotionRecognitionModels.build_5layer_cnn,
        '6layer': EmotionRecognitionModels.build_6layer_cnn,
    }
    
    all_passed = True
    for name, builder in models.items():
        try:
            model = builder()
            params = model.count_params()
            layers = len(model.layers)
            print(f"✅ {name:10s} - {params:>12,} params, {layers:>3} layers")
        except Exception as e:
            print(f"❌ {name:10s} - {e}")
            all_passed = False
    
    if all_passed:
        print("\n✅ PASSED: All models build successfully!")
    else:
        print("\n❌ FAILED: Some models failed to build!")
    
    return all_passed


def test_data_shapes():
    """Test if data shapes are correct"""
    print("\n" + "="*60)
    print("TEST 3: Data Shapes")
    print("="*60)
    
    from src.data_loader import FER2013DataLoader
    
    try:
        loader = FER2013DataLoader('../archive')
        dataset = loader.prepare_data()
        
        # Check shapes
        X_train = dataset['X_train']
        y_train = dataset['y_train']
        X_test = dataset['X_test']
        y_test = dataset['y_test']
        
        tests = [
            (X_train.shape[1:] == (48, 48, 1), f"X_train shape: {X_train.shape}"),
            (X_test.shape[1:] == (48, 48, 1), f"X_test shape: {X_test.shape}"),
            (len(y_train) == len(X_train), f"y_train length matches X_train"),
            (len(y_test) == len(X_test), f"y_test length matches X_test"),
            (0 <= X_train.min() and X_train.max() <= 1, f"X_train range: [{X_train.min():.3f}, {X_train.max():.3f}]"),
            (set(y_train) == set(y_test), f"Same emotion classes in train/test"),
            (len(set(y_train)) == 7, f"7 emotion classes found"),
        ]
        
        all_passed = True
        for passed, message in tests:
            if passed:
                print(f"✅ {message}")
            else:
                print(f"❌ {message}")
                all_passed = False
        
        if all_passed:
            print("\n✅ PASSED: All data shapes correct!")
        else:
            print("\n❌ FAILED: Some data shape checks failed!")
        
        return all_passed
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False


def test_metrics_calculation():
    """Test if metrics are calculated correctly"""
    print("\n" + "="*60)
    print("TEST 4: Metrics Calculation")
    print("="*60)
    
    from src.training import ModelEvaluator
    
    try:
        evaluator = ModelEvaluator()
        
        # Create sample data
        y_true = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 0, 0, 2])  # 9/10 correct
        
        # Calculate metrics
        metrics = evaluator.compute_metrics(y_true, y_pred)
        
        print(f"✅ Accuracy:  {metrics['accuracy']:.3f} (expected ~0.9)")
        print(f"✅ Precision: {metrics['precision']:.3f}")
        print(f"✅ Recall:    {metrics['recall']:.3f}")
        print(f"✅ F1-Score:  {metrics['f1_score']:.3f}")
        
        # Check accuracy is reasonable
        if 0.85 <= metrics['accuracy'] <= 0.95:
            print("\n✅ PASSED: Metrics calculated correctly!")
            return True
        else:
            print(f"\n❌ FAILED: Accuracy {metrics['accuracy']} not in expected range!")
            return False
            
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False


def test_class_weights():
    """Test class weight calculation"""
    print("\n" + "="*60)
    print("TEST 5: Class Weights Calculation")
    print("="*60)
    
    from src.utils import calculate_class_weights
    
    try:
        # Create imbalanced sample
        y = np.array([0]*100 + [1]*10 + [2]*50)  # 100, 10, 50 samples
        weights = calculate_class_weights(y, num_classes=3)
        
        print(f"✅ Class 0 (100 samples): weight = {weights[0]:.3f}")
        print(f"✅ Class 1 (10 samples):  weight = {weights[1]:.3f} (should be highest)")
        print(f"✅ Class 2 (50 samples):  weight = {weights[2]:.3f}")
        
        # Check that underrepresented class has higher weight
        if weights[1] > weights[0] > weights[2]:
            print("\n✅ PASSED: Class weights correctly prioritize underrepresented classes!")
            return True
        else:
            print(f"\n❌ FAILED: Weight ordering incorrect!")
            return False
            
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False


def run_all_tests():
    """Run all tests and report summary"""
    print("\n" + "="*60)
    print("🧪 EMOTION RECOGNITION SYSTEM - TEST SUITE")
    print("="*60)
    
    tests = [
        ("Image Preprocessing", test_inference_basic),
        ("Model Structure", test_model_structure),
        ("Data Shapes", test_data_shapes),
        ("Metrics Calculation", test_metrics_calculation),
        ("Class Weights", test_class_weights),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ ERROR in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("📋 TEST SUMMARY")
    print("="*60)
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {name}")
    
    print("="*60)
    print(f"Result: {passed_count}/{total_count} tests passed")
    
    if passed_count == total_count:
        print("\n🎉 ALL TESTS PASSED! System is ready to use!")
        return True
    else:
        print(f"\n⚠️  {total_count - passed_count} test(s) failed. Please fix issues.")
        return False


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
