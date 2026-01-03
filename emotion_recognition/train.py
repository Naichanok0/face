"""
Main training script for emotion recognition models
Based on "An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks"
"""
import sys
from pathlib import Path
import numpy as np
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from data_loader import FER2013DataLoader
from models import EmotionRecognitionModels
from training import TrainingManager, ModelEvaluator


def main():
    parser = argparse.ArgumentParser(
        description='Train emotion recognition models on FER2013 dataset'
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
    print("Training Model")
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
        model_name=args.model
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
    
    # Save results
    results = {
        'model': args.model,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'test_metrics': metrics,
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'test_samples': len(X_test)
    }
    
    trainer.save_training_config(results, args.model)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
