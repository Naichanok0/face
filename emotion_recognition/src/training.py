"""
Training utilities for emotion recognition models
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.utils import to_categorical
from pathlib import Path
from datetime import datetime
import json
from typing import Dict, Tuple, List


class TrainingManager:
    """Manage model training, validation, and evaluation"""
    
    def __init__(self, model_dir: str = None):
        """
        Initialize training manager
        
        Args:
            model_dir: Directory to save trained models
        """
        self.model_dir = Path(model_dir) if model_dir else Path('models')
        self.model_dir.mkdir(exist_ok=True)
        self.history = None
        
    def prepare_labels(self, y: np.ndarray, num_classes: int = 7) -> np.ndarray:
        """
        Convert labels to one-hot encoding
        
        Args:
            y: Array of labels
            num_classes: Number of emotion classes
            
        Returns:
            One-hot encoded labels
        """
        return to_categorical(y, num_classes)
    
    def train_model(
        self, 
        model: keras.Model,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        epochs: int = 100,
        batch_size: int = 32,
        model_name: str = None,
        class_weights: Dict = None
    ) -> Dict:
        """
        Train a model with optional validation
        
        Args:
            model: Keras model to train
            X_train: Training images
            y_train: Training labels
            X_val: Validation images (optional)
            y_val: Validation labels (optional)
            epochs: Number of training epochs
            batch_size: Batch size for training
            model_name: Name for saving the model
            class_weights: Dictionary of class weights for imbalanced data
            
        Returns:
            Training history dictionary
        """
        # Prepare labels
        y_train_cat = self.prepare_labels(y_train)
        
        if X_val is not None:
            y_val_cat = self.prepare_labels(y_val)
            validation_data = (X_val, y_val_cat)
        else:
            validation_data = None
        
        # Create callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if validation_data else 'loss',
                patience=15,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if validation_data else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Train model
        print(f"Training model for {epochs} epochs...")
        history = model.fit(
            X_train, y_train_cat,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        self.history = history
        
        # Save model if name provided
        if model_name:
            self.save_model(model, model_name)
        
        return history.history
    
    def evaluate_model(
        self,
        model: keras.Model,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """
        Evaluate model on test data
        
        Args:
            model: Trained Keras model
            X_test: Test images
            y_test: Test labels
            
        Returns:
            Dictionary with loss and accuracy
        """
        y_test_cat = self.prepare_labels(y_test)
        
        print("Evaluating model on test data...")
        loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)
        
        return {
            'loss': loss,
            'accuracy': accuracy
        }
    
    def save_model(self, model: keras.Model, model_name: str):
        """
        Save model to disk
        
        Args:
            model: Keras model to save
            model_name: Name for the model
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = self.model_dir / f"{model_name}_{timestamp}.h5"
        model.save(str(model_path))
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str) -> keras.Model:
        """
        Load a trained model
        
        Args:
            model_path: Path to saved model
            
        Returns:
            Loaded Keras model
        """
        return keras.models.load_model(model_path)
    
    def save_training_config(self, config: Dict, config_name: str):
        """
        Save training configuration
        
        Args:
            config: Configuration dictionary
            config_name: Name for the config file
        """
        config_path = self.model_dir / f"{config_name}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
        print(f"Config saved to {config_path}")


class ModelEvaluator:
    """Evaluate model performance with detailed metrics"""
    
    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    @staticmethod
    def get_predictions(model: keras.Model, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get model predictions
        
        Args:
            model: Trained Keras model
            X: Input images
            
        Returns:
            Predicted class indices and probabilities
        """
        predictions = model.predict(X)
        predicted_classes = np.argmax(predictions, axis=1)
        return predicted_classes, predictions
    
    @staticmethod
    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Compute evaluation metrics (Accuracy, Precision, Recall, F1)
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        return metrics
    
    @staticmethod
    def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Get confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Confusion matrix
        """
        from sklearn.metrics import confusion_matrix
        return confusion_matrix(y_true, y_pred)
