"""
Training script with automatic handling of imbalanced data
Usage: python train_balanced.py --model 5layer --epochs 100
"""
import sys
from pathlib import Path
import numpy as np
import argparse

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import FER2013DataLoader
from models import EmotionRecognitionModels
from training import TrainingManager, ModelEvaluator
from utils import (
    calculate_class_weights, 
    print_class_distribution,
    get_balanced_class_weights,
    print_sample_imbalance_info
)


def main():
    parser = argparse.ArgumentParser(
        description='Train emotion recognition models with automatic class balancing'
    )
    parser.add_argument(
        '--data-path',
        type=str,
        default='../archive',
        help='Path to archive folder with train/test data'
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=['5layer', '6layer', 'vgg16', 'resnet50'],
        default='5layer',
        help='Model architecture to train'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--use-class-weights',
        action='store_true',
        default=True,
        help='Use class weights for imbalanced data (default: True)'
    )
    
    args = parser.parse_args()
    
    # Load dataset
    print("=" * 60)
    print("Loading FER2013 Dataset")
    print("=" * 60)
    
    loader = FER2013DataLoader(args.data_path)
    dataset = loader.prepare_data()
    
    X_train = dataset['X_train']
    y_train = dataset['y_train']
    X_test = dataset['X_test']
    y_test = dataset['y_test']
    
    # Split test data into validation and test
    split_idx = len(X_test) // 2
    X_val, X_test = X_test[:split_idx], X_test[split_idx:]
    y_val, y_test = y_test[:split_idx], y_test[split_idx:]
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_val shape: {X_val.shape}")
    print(f"X_test shape: {X_test.shape}")
    
    # Analyze class distribution
    print("\n" + "=" * 60)
    print("Class Distribution Analysis")
    print("=" * 60)
    
    emotion_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    print_class_distribution(y_train, emotion_names)
    print_sample_imbalance_info(y_train, emotion_names)
    
    # Calculate class weights
    print("\n" + "=" * 60)
    print("Calculating Class Weights")
    print("=" * 60)
    
    class_weights = get_balanced_class_weights(y_train, num_classes=7)
    
    # Build model
    print("\n" + "=" * 60)
    print(f"Building {args.model.upper()} Model")
    print("=" * 60)
    
    if args.model == '5layer':
        model = EmotionRecognitionModels.build_5layer_cnn()
    elif args.model == '6layer':
        model = EmotionRecognitionModels.build_6layer_cnn()
    elif args.model == 'vgg16':
        model = EmotionRecognitionModels.build_vgg16_transfer_learning()
    elif args.model == 'resnet50':
        model = EmotionRecognitionModels.build_resnet50_transfer_learning()
    
    print(model.summary())
    
    # Train model
    print("\n" + "=" * 60)
    print("Training Model (with Class Weights)")
    print("=" * 60)
    
    trainer = TrainingManager(model_dir='./models')
    
    history = trainer.train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_name=f"{args.model}_balanced",
        class_weights=class_weights if args.use_class_weights else None
    )
    
    # Evaluate model
    print("\n" + "=" * 60)
    print("Evaluating Model")
    print("=" * 60)
    
    evaluator = ModelEvaluator()
    
    # Test set evaluation
    y_pred_test, _ = evaluator.get_predictions(model, X_test)
    metrics = evaluator.compute_metrics(y_test, y_pred_test)
    
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Test Precision: {metrics['precision']:.4f}")
    print(f"Test Recall: {metrics['recall']:.4f}")
    print(f"Test F1-Score: {metrics['f1_score']:.4f}")
    
    # Per-class metrics
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred_test)
    
    print("\n" + "=" * 60)
    print("Per-Class Performance")
    print("=" * 60)
    
    for i, emotion in enumerate(emotion_names):
        print(f"{emotion:10s}: Precision={precision[i]:.3f}, Recall={recall[i]:.3f}, F1={f1[i]:.3f}")
    
    # Save results
    results = {
        'model': args.model,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'test_metrics': metrics,
        'per_class_metrics': {
            emotion: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i])
            }
            for i, emotion in enumerate(emotion_names)
        },
        'class_weights': {str(k): v for k, v in class_weights.items()},
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'test_samples': len(X_test)
    }
    
    trainer.save_training_config(results, f"{args.model}_balanced")
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\n✅ Model saved with class weights applied")
    print(f"✅ Best for handling Disgust and other underrepresented classes")


if __name__ == '__main__':
    main()
