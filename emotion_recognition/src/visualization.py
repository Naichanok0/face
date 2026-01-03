"""
Visualization utilities for emotion recognition analysis
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from typing import List, Tuple, Dict


class EmotionVisualizer:
    """Visualization tools for emotion recognition"""
    
    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    EMOTION_COLORS = {
        'angry': '#FF4444',
        'disgust': '#FF9900',
        'fear': '#9933FF',
        'happy': '#00FF00',
        'neutral': '#FFFFFF',
        'sad': '#0088FF',
        'surprise': '#FFFF00'
    }
    
    @staticmethod
    def plot_images_grid(images: np.ndarray, labels: np.ndarray = None, 
                        title: str = "", cols: int = 5, figsize: Tuple = (15, 10)):
        """
        Plot images in a grid
        
        Args:
            images: Array of images
            labels: Optional labels for each image
            title: Title for the figure
            cols: Number of columns in grid
            figsize: Figure size
        """
        num_images = len(images)
        rows = (num_images + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten()
        
        for i in range(num_images):
            img = images[i].squeeze()
            axes[i].imshow(img, cmap='gray')
            
            if labels is not None:
                axes[i].set_title(EmotionVisualizer.EMOTIONS[labels[i]])
            
            axes[i].axis('off')
        
        # Hide remaining subplots
        for i in range(num_images, len(axes)):
            axes[i].axis('off')
        
        if title:
            fig.suptitle(title, fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        return fig, axes
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                             figsize: Tuple = (10, 8)):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            figsize: Figure size
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=figsize)
        emotions = EmotionVisualizer.EMOTIONS
        
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=emotions)
        disp.plot(ax=ax, cmap='Blues', values_format='d')
        
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        return fig, ax
    
    @staticmethod
    def plot_class_distribution(y: np.ndarray, title: str = "Class Distribution"):
        """
        Plot class distribution
        
        Args:
            y: Array of labels
            title: Plot title
        """
        emotions = EmotionVisualizer.EMOTIONS
        counts = [np.sum(y == i) for i in range(len(emotions))]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Bar chart
        colors = [EmotionVisualizer.EMOTION_COLORS[e] for e in emotions]
        ax1.bar(emotions, counts, color=colors, alpha=0.7)
        ax1.set_ylabel('Count')
        ax1.set_title(title)
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3)
        
        # Pie chart
        ax2.pie(counts, labels=emotions, autopct='%1.1f%%', startangle=90)
        ax2.set_title(f'{title} (Percentage)')
        
        plt.tight_layout()
        return fig, (ax1, ax2)
    
    @staticmethod
    def plot_training_history(history: Dict, figsize: Tuple = (12, 4)):
        """
        Plot training history
        
        Args:
            history: Training history dictionary from model.fit()
            figsize: Figure size
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Accuracy
        if 'accuracy' in history:
            axes[0].plot(history['accuracy'], label='Training', alpha=0.8, linewidth=2)
            if 'val_accuracy' in history:
                axes[0].plot(history['val_accuracy'], label='Validation', alpha=0.8, linewidth=2)
        
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Loss
        if 'loss' in history:
            axes[1].plot(history['loss'], label='Training', alpha=0.8, linewidth=2)
            if 'val_loss' in history:
                axes[1].plot(history['val_loss'], label='Validation', alpha=0.8, linewidth=2)
        
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Model Loss')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        return fig, axes
    
    @staticmethod
    def plot_predictions(images: np.ndarray, y_true: np.ndarray, 
                        y_pred: np.ndarray, probabilities: np.ndarray = None,
                        figsize: Tuple = (15, 10)):
        """
        Plot predictions with images
        
        Args:
            images: Array of images
            y_true: True labels
            y_pred: Predicted labels
            probabilities: Prediction probabilities (optional)
            figsize: Figure size
        """
        num_images = min(len(images), 15)
        
        fig, axes = plt.subplots(3, 5, figsize=figsize)
        axes = axes.flatten()
        
        emotions = EmotionVisualizer.EMOTIONS
        
        for i in range(num_images):
            img = images[i].squeeze()
            true_emotion = emotions[y_true[i]]
            pred_emotion = emotions[y_pred[i]]
            
            axes[i].imshow(img, cmap='gray')
            
            # Color based on correctness
            color = 'green' if y_true[i] == y_pred[i] else 'red'
            
            title = f"True: {true_emotion}\nPred: {pred_emotion}"
            
            if probabilities is not None:
                confidence = probabilities[i].max()
                title += f"\nConf: {confidence:.2%}"
            
            axes[i].set_title(title, color=color, fontweight='bold')
            axes[i].axis('off')
        
        # Hide remaining subplots
        for i in range(num_images, len(axes)):
            axes[i].axis('off')
        
        fig.suptitle('Predictions (Green=Correct, Red=Wrong)', 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig, axes
    
    @staticmethod
    def plot_metrics_comparison(metrics_list: List[Dict], model_names: List[str],
                               figsize: Tuple = (12, 5)):
        """
        Compare metrics across multiple models
        
        Args:
            metrics_list: List of metric dictionaries
            model_names: List of model names
            figsize: Figure size
        """
        fig, axes = plt.subplots(1, 4, figsize=figsize)
        
        metric_keys = ['accuracy', 'precision', 'recall', 'f1_score']
        
        for idx, metric_key in enumerate(metric_keys):
            values = [metrics[metric_key] for metrics in metrics_list]
            
            axes[idx].bar(model_names, values, alpha=0.7, color='steelblue')
            axes[idx].set_ylabel(metric_key.capitalize())
            axes[idx].set_title(metric_key.capitalize())
            axes[idx].set_ylim([0, 1])
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig, axes
    
    @staticmethod
    def plot_prediction_probabilities(probabilities: np.ndarray, y_true: np.ndarray,
                                     num_samples: int = 10, figsize: Tuple = (15, 8)):
        """
        Plot prediction probabilities
        
        Args:
            probabilities: Prediction probabilities
            y_true: True labels
            num_samples: Number of samples to plot
            figsize: Figure size
        """
        emotions = EmotionVisualizer.EMOTIONS
        num_samples = min(num_samples, len(probabilities))
        
        fig, axes = plt.subplots(2, 5, figsize=figsize)
        axes = axes.flatten()
        
        for i in range(num_samples):
            probs = probabilities[i]
            true_emotion = emotions[y_true[i]]
            
            colors = ['green' if j == y_true[i] else 'steelblue' for j in range(len(emotions))]
            
            axes[i].barh(emotions, probs, color=colors, alpha=0.7)
            axes[i].set_xlim([0, 1])
            axes[i].set_title(f'True: {true_emotion}')
            axes[i].grid(axis='x', alpha=0.3)
        
        # Hide remaining
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
        
        fig.suptitle('Prediction Probability Distributions (Green=True Class)', 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig, axes


def compare_models(results_dict: Dict):
    """
    Create a comparison visualization of multiple model results
    
    Args:
        results_dict: Dictionary with model names as keys and metrics as values
    """
    models = list(results_dict.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        values = [results_dict[model].get(metric, 0) for model in models]
        
        axes[idx].bar(models, values, alpha=0.7, color='steelblue')
        axes[idx].set_ylabel('Score')
        axes[idx].set_title(metric.capitalize())
        axes[idx].set_ylim([0, 1])
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for i, v in enumerate(values):
            axes[idx].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
    
    fig.suptitle('Model Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig, axes
