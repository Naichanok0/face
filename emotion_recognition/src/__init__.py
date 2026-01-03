"""
Facial Emotion Recognition with CNNs

This package implements CNN models for facial emotion recognition based on the FER2013 dataset.

Based on: "An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks"
Authors: Christian Białek, Andrzej Matiołański, Michał Grega
"""

__version__ = "1.0.0"
__author__ = "Implementation based on Białek et al."

from .data_loader import FER2013DataLoader
from .models import EmotionRecognitionModels
from .training import TrainingManager, ModelEvaluator
from .visualization import EmotionVisualizer

__all__ = [
    'FER2013DataLoader',
    'EmotionRecognitionModels',
    'TrainingManager',
    'ModelEvaluator',
    'EmotionVisualizer',
]
