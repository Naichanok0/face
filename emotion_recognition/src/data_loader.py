"""
Data loading and preprocessing utilities for FER2013 dataset
"""
import os
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, List, Dict
from sklearn.preprocessing import LabelEncoder
import pickle


class FER2013DataLoader:
    """Load and preprocess FER2013 dataset"""
    
    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    IMAGE_SIZE = (48, 48)
    
    def __init__(self, data_path: str):
        """
        Initialize data loader
        
        Args:
            data_path: Path to the archive folder containing train/test subdirectories
        """
        self.data_path = Path(data_path)
        self.train_path = self.data_path / 'train'
        self.test_path = self.data_path / 'test'
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.EMOTIONS)
        
    def load_images_from_folder(self, folder_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load all images from a folder
        
        Args:
            folder_path: Path to folder containing images
            
        Returns:
            images: Array of image data
            labels: Array of labels
        """
        images = []
        labels = []
        
        if not folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        for emotion_idx, emotion in enumerate(self.EMOTIONS):
            emotion_folder = folder_path / emotion
            if not emotion_folder.exists():
                print(f"Warning: {emotion} folder not found")
                continue
                
            image_files = list(emotion_folder.glob('*.jpg'))
            print(f"Loading {len(image_files)} {emotion} images...")
            
            for img_file in image_files:
                try:
                    img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, self.IMAGE_SIZE)
                        images.append(img)
                        labels.append(emotion_idx)
                except Exception as e:
                    print(f"Error loading {img_file}: {e}")
        
        return np.array(images), np.array(labels)
    
    def load_dataset(self) -> Dict:
        """
        Load training and test datasets
        
        Returns:
            Dictionary with X_train, y_train, X_test, y_test
        """
        print("Loading training data...")
        X_train, y_train = self.load_images_from_folder(self.train_path)
        
        print("Loading test data...")
        X_test, y_test = self.load_images_from_folder(self.test_path)
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test
        }
    
    @staticmethod
    def normalize_images(images: np.ndarray) -> np.ndarray:
        """
        Normalize images to [0, 1] range
        
        Args:
            images: Array of images
            
        Returns:
            Normalized images
        """
        return images.astype('float32') / 255.0
    
    @staticmethod
    def add_channel_dimension(images: np.ndarray) -> np.ndarray:
        """
        Add channel dimension for grayscale images
        
        Args:
            images: Array of images (H, W)
            
        Returns:
            Images with channel dimension (H, W, 1)
        """
        if len(images.shape) == 3:
            return np.expand_dims(images, axis=-1)
        return images
    
    def prepare_data(self) -> Dict:
        """
        Load and preprocess data
        
        Returns:
            Dictionary with processed X_train, y_train, X_test, y_test
        """
        dataset = self.load_dataset()
        
        # Normalize
        dataset['X_train'] = self.normalize_images(dataset['X_train'])
        dataset['X_test'] = self.normalize_images(dataset['X_test'])
        
        # Add channel dimension
        dataset['X_train'] = self.add_channel_dimension(dataset['X_train'])
        dataset['X_test'] = self.add_channel_dimension(dataset['X_test'])
        
        print(f"Training data shape: {dataset['X_train'].shape}")
        print(f"Test data shape: {dataset['X_test'].shape}")
        
        return dataset
