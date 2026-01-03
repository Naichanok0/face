"""
CNN models for facial emotion recognition based on the paper
"An Efficient Approach to Face Emotion Recognition with Convolutional Neural Networks"
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


class EmotionRecognitionModels:
    """Collection of emotion recognition CNN models"""
    
    NUM_EMOTIONS = 7
    INPUT_SHAPE = (48, 48, 1)
    
    @staticmethod
    def build_5layer_cnn() -> keras.Model:
        """
        Build 5-layer CNN model as described in the paper
        
        Architecture (from Table 3):
        - Input: 48x48x1
        - Conv2D(32) + BatchNorm + MaxPooling
        - Conv2D(64) + BatchNorm + MaxPooling  
        - Conv2D(128) + BatchNorm + MaxPooling
        - Conv2D(256) + BatchNorm + MaxPooling
        - Conv2D(512) + BatchNorm + Flatten
        - Dense layers with ReLU
        
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Input layer: 48x48x1
            layers.Input(shape=EmotionRecognitionModels.INPUT_SHAPE),
            
            # Conv block 1
            layers.Conv2D(32, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 2
            layers.Conv2D(64, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 3
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 4
            layers.Conv2D(256, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 5
            layers.Conv2D(512, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.Dropout(0.25),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(EmotionRecognitionModels.NUM_EMOTIONS, activation='softmax')
        ])
        
        model.compile(
            loss='categorical_crossentropy',
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        return model
    
    @staticmethod
    def build_6layer_cnn() -> keras.Model:
        """
        Build 6-layer CNN model as described in the paper
        
        Architecture (from Table 5):
        - Input: 48x48x1
        - Conv2D(32) + BatchNorm + MaxPooling
        - Conv2D(64) + BatchNorm + MaxPooling
        - Conv2D(128) + BatchNorm + MaxPooling
        - Conv2D(256) + BatchNorm + MaxPooling
        - Conv2D(512) + BatchNorm + MaxPooling
        - Conv2D(512) + BatchNorm + GlobalAveragePooling
        - Dense layers with ReLU
        
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Input layer: 48x48x1
            layers.Input(shape=EmotionRecognitionModels.INPUT_SHAPE),
            
            # Conv block 1
            layers.Conv2D(32, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 2
            layers.Conv2D(64, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 3
            layers.Conv2D(128, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 4
            layers.Conv2D(256, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 5
            layers.Conv2D(512, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Conv block 6
            layers.Conv2D(512, (3, 3), padding='same'),
            layers.BatchNormalization(),
            layers.Activation('relu'),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.25),
            
            # Flatten and Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(EmotionRecognitionModels.NUM_EMOTIONS, activation='softmax')
        ])
        
        model.compile(
            loss='categorical_crossentropy',
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        return model
    
    @staticmethod
    def build_vgg16_transfer_learning() -> keras.Model:
        """
        Build VGG16-based transfer learning model
        
        Uses pre-trained VGG16 weights with custom top layers for emotion recognition
        
        Returns:
            Compiled Keras model
        """
        # Load pre-trained VGG16
        base_model = keras.applications.VGG16(
            input_shape=EmotionRecognitionModels.INPUT_SHAPE,
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom top layers
        model = models.Sequential([
            layers.Input(shape=EmotionRecognitionModels.INPUT_SHAPE),
            
            # Convert grayscale to RGB for VGG16
            layers.Lambda(lambda x: tf.repeat(x, 3, axis=-1)),
            
            base_model,
            
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(EmotionRecognitionModels.NUM_EMOTIONS, activation='softmax')
        ])
        
        model.compile(
            loss='categorical_crossentropy',
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        return model
    
    @staticmethod
    def build_resnet50_transfer_learning() -> keras.Model:
        """
        Build ResNet50-based transfer learning model
        
        Uses pre-trained ResNet50 weights with custom top layers for emotion recognition
        
        Returns:
            Compiled Keras model
        """
        # Load pre-trained ResNet50
        base_model = keras.applications.ResNet50(
            input_shape=EmotionRecognitionModels.INPUT_SHAPE,
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom top layers
        model = models.Sequential([
            layers.Input(shape=EmotionRecognitionModels.INPUT_SHAPE),
            
            # Convert grayscale to RGB for ResNet50
            layers.Lambda(lambda x: tf.repeat(x, 3, axis=-1)),
            
            base_model,
            
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(EmotionRecognitionModels.NUM_EMOTIONS, activation='softmax')
        ])
        
        model.compile(
            loss='categorical_crossentropy',
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            metrics=['accuracy']
        )
        
        return model
