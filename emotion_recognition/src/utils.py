"""
Utility functions for handling imbalanced datasets
"""
import numpy as np
from typing import Dict


def calculate_class_weights(y: np.ndarray, num_classes: int = 7) -> Dict:
    """
    Calculate class weights for imbalanced datasets
    
    Weights are calculated as: (total_samples) / (num_classes * samples_per_class)
    
    Classes with fewer samples get higher weights
    
    Args:
        y: Array of class labels
        num_classes: Number of classes
        
    Returns:
        Dictionary mapping class index to weight
        
    Example:
        >>> y = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
        >>> weights = calculate_class_weights(y, num_classes=3)
        >>> print(weights)
        {0: 1.0, 1: 1.5, 2: 0.75}
    """
    total_samples = len(y)
    class_weights = {}
    
    for i in range(num_classes):
        class_count = np.sum(y == i)
        if class_count > 0:
            weight = total_samples / (num_classes * class_count)
            class_weights[i] = weight
        else:
            class_weights[i] = 1.0
    
    # Normalize so minimum weight is 1.0
    min_weight = min(class_weights.values())
    for key in class_weights:
        class_weights[key] = class_weights[key] / min_weight
    
    return class_weights


def print_class_distribution(y: np.ndarray, emotion_names: list = None):
    """
    Print the distribution of classes
    
    Args:
        y: Array of class labels
        emotion_names: List of emotion names (optional)
    """
    if emotion_names is None:
        emotion_names = [f"Class {i}" for i in range(len(np.unique(y)))]
    
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    
    print("\n📊 Class Distribution:")
    print("=" * 60)
    
    for class_idx, count in zip(unique, counts):
        percentage = (count / total) * 100
        emotion = emotion_names[class_idx] if class_idx < len(emotion_names) else f"Class {class_idx}"
        
        # Create bar
        bar_length = int(percentage / 2)
        bar = "█" * bar_length + "░" * (50 - bar_length)
        
        print(f"{emotion:15} | {bar} | {count:5d} ({percentage:5.1f}%)")
    
    print("=" * 60)
    print(f"{'Total':15} | {'':52} | {total:5d} (100.0%)\n")


def get_balanced_class_weights(y: np.ndarray, num_classes: int = 7) -> Dict:
    """
    Get class weights specifically for FER2013 emotion dataset
    
    Args:
        y: Array of emotion labels (0-6)
        num_classes: Number of emotions (default: 7)
        
    Returns:
        Dictionary of class weights
    """
    emotion_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    weights = calculate_class_weights(y, num_classes)
    
    print("\n⚖️ Class Weights (for imbalanced data):")
    print("=" * 60)
    print(f"{'Emotion':15} | {'Weight':10} | {'Notes'}")
    print("-" * 60)
    
    for i, (class_idx, weight) in enumerate(sorted(weights.items())):
        emotion = emotion_names[class_idx] if class_idx < len(emotion_names) else f"Class {class_idx}"
        
        notes = ""
        if weight > 2.0:
            notes = "⚠️ Underrepresented"
        elif weight > 1.5:
            notes = "⚠️ Less samples"
        elif weight < 0.5:
            notes = "ℹ️ Overrepresented"
        
        print(f"{emotion:15} | {weight:10.2f} | {notes}")
    
    print("=" * 60)
    print("Note: Classes with fewer samples get higher weights\n")
    
    return weights


def print_sample_imbalance_info(y_train: np.ndarray, emotion_names: list = None):
    """
    Print detailed information about class imbalance
    
    Args:
        y_train: Training labels
        emotion_names: List of emotion names
    """
    if emotion_names is None:
        emotion_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    unique, counts = np.unique(y_train, return_counts=True)
    
    max_count = counts.max()
    min_count = counts.min()
    imbalance_ratio = max_count / min_count
    
    print("\n⚠️ Class Imbalance Analysis:")
    print("=" * 60)
    print(f"Most represented: {emotion_names[unique[counts.argmax()]]} ({max_count} samples)")
    print(f"Least represented: {emotion_names[unique[counts.argmin()]]} ({min_count} samples)")
    print(f"Imbalance ratio: {imbalance_ratio:.1f}x")
    print(f"Total samples: {len(y_train)}")
    print("=" * 60)
    
    if imbalance_ratio > 10:
        print("\n🔴 SEVERE IMBALANCE!")
        print("   Recommendation: Use class_weights or oversampling")
    elif imbalance_ratio > 5:
        print("\n🟡 MODERATE IMBALANCE")
        print("   Recommendation: Use class_weights")
    elif imbalance_ratio > 2:
        print("\n🟢 MILD IMBALANCE")
        print("   Recommendation: Monitor training closely")
    else:
        print("\n🟢 BALANCED")
        print("   No special handling needed")
    
    print()
