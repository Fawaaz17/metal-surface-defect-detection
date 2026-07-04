import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src import config

def build_custom_cnn(input_shape=config.INPUT_SHAPE, num_classes=len(config.CLASSES)):
    """
    Builds and compiles a custom CNN architecture for multi-class metal defect classification.
    
    Architecture Design (Functional API):
    - Input Layer: accepts (224, 224, 3) preprocessed composite images.
    - Conv Block 1: 32 filters (3x3), Batch Normalization, ReLU, MaxPool (2x2), Dropout (0.25)
    - Conv Block 2: 64 filters (3x3), Batch Normalization, ReLU, MaxPool (2x2), Dropout (0.25)
    - Conv Block 3: 128 filters (3x3), Batch Normalization, ReLU, MaxPool (2x2), Dropout (0.3)
    - Conv Block 4: 256 filters (3x3), Batch Normalization, ReLU, MaxPool (2x2), Dropout (0.4)
    - GlobalAveragePooling2D: reduces spatial dimensions to 1D feature vector while preventing overfitting.
    - Dense Block: Fully Connected layer with 128 units, Batch Normalization, ReLU, Dropout (0.5).
    - Output Layer: Fully Connected layer with `num_classes` units and Softmax activation.
    
    Args:
        input_shape: tuple representing the shape of the input image.
        num_classes: integer, number of classification categories.
        
    Returns:
        A compiled Keras Model instance.
    """
    inputs = keras.Input(shape=input_shape)
    
    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2d_1")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2d_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2d_3")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2d_4")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.4)(x)
    
    # Dimensionality reduction (Global Average Pooling is preferred over Flatten)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Dense classifier head
    x = layers.Dense(128, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="Custom_CNN")
    
    return model
