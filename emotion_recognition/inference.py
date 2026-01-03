"""
Inference script for emotion recognition on new images
"""
import sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import Tuple, Dict

sys.path.insert(0, str(Path(__file__).parent / 'src'))

from training import TrainingManager, ModelEvaluator


class EmotionPredictor:
    """Predict emotions on new images"""
    
    EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    EMOTION_COLORS = {
        'angry': (0, 0, 255),      # Red
        'disgust': (0, 165, 255),  # Orange
        'fear': (128, 0, 128),     # Purple
        'happy': (0, 255, 0),      # Green
        'neutral': (255, 255, 255),# White
        'sad': (255, 0, 0),        # Blue
        'surprise': (0, 255, 255)  # Yellow
    }
    
    def __init__(self, model_path: str):
        """
        Initialize emotion predictor
        
        Args:
            model_path: Path to trained model file
        """
        self.trainer = TrainingManager()
        self.model = self.trainer.load_model(model_path)
        print(f"Model loaded from {model_path}")
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        """
        Load and preprocess an image for prediction
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array
        """
        # Read image in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Resize to 48x48
        img = cv2.resize(img, (48, 48))
        
        # Normalize
        img = img.astype('float32') / 255.0
        
        # Add batch and channel dimensions
        img = np.expand_dims(img, axis=-1)
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def predict_emotion(self, image_path: str) -> Dict:
        """
        Predict emotion for an image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with emotion predictions
        """
        # Preprocess image
        img_array = self.preprocess_image(image_path)
        
        # Get predictions
        predictions = self.model.predict(img_array, verbose=0)[0]
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class]
        
        # Create results dictionary
        results = {
            'emotion': self.EMOTIONS[predicted_class],
            'confidence': float(confidence),
            'all_predictions': {
                emotion: float(pred) 
                for emotion, pred in zip(self.EMOTIONS, predictions)
            }
        }
        
        return results
    
    def visualize_prediction(self, image_path: str, save_path: str = None):
        """
        Visualize image with predicted emotion
        
        Args:
            image_path: Path to image file
            save_path: Path to save visualization (optional)
        """
        # Read original image
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get prediction
        results = self.predict_emotion(image_path)
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show image with emotion label
        axes[0].imshow(img_rgb)
        emotion = results['emotion']
        confidence = results['confidence']
        title = f"{emotion.capitalize()}\nConfidence: {confidence:.2%}"
        axes[0].set_title(title, fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Show confidence bar chart
        emotions = self.EMOTIONS
        confidences = [results['all_predictions'][e] for e in emotions]
        colors = [self.EMOTION_COLORS[e] for e in emotions]
        colors_normalized = [(c[2]/255, c[1]/255, c[0]/255) for c in colors]
        
        axes[1].bar(emotions, confidences, color=colors_normalized)
        axes[1].set_ylabel('Confidence')
        axes[1].set_title('Emotion Probabilities')
        axes[1].set_ylim([0, 1])
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
    
    def batch_predict(self, image_folder: str) -> list:
        """
        Predict emotions for all images in a folder
        
        Args:
            image_folder: Path to folder containing images
            
        Returns:
            List of prediction results
        """
        image_folder = Path(image_folder)
        results = []
        
        image_files = list(image_folder.glob('*.jpg')) + list(image_folder.glob('*.png'))
        
        for image_path in image_files:
            try:
                result = self.predict_emotion(str(image_path))
                result['image'] = str(image_path)
                results.append(result)
                print(f"{image_path.name}: {result['emotion']} ({result['confidence']:.2%})")
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
        
        return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict emotions on images')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--image', type=str, help='Path to image file')
    parser.add_argument('--folder', type=str, help='Path to folder with images')
    parser.add_argument('--save', type=str, help='Path to save visualization')
    
    args = parser.parse_args()
    
    predictor = EmotionPredictor(args.model)
    
    if args.image:
        result = predictor.predict_emotion(args.image)
        print(f"\nPredicted Emotion: {result['emotion']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("\nAll Predictions:")
        for emotion, conf in sorted(result['all_predictions'].items(), 
                                   key=lambda x: x[1], reverse=True):
            print(f"  {emotion:10s}: {conf:.4f}")
        
        if args.save:
            predictor.visualize_prediction(args.image, args.save)
        else:
            predictor.visualize_prediction(args.image)
    
    elif args.folder:
        results = predictor.batch_predict(args.folder)
        print(f"\n\nProcessed {len(results)} images")
