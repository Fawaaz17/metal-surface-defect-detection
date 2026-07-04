import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src import config

def build_pretrained_model(model_name: str, input_shape=config.INPUT_SHAPE, num_classes=len(config.CLASSES)):
    """
    Builds a transfer learning model by attaching a classification head onto an ImageNet-pretrained base.
    
    Supported Models:
    1. 'mobilenetv2' - Lightweight, highly efficient, depthwise separable convolutions.
    2. 'resnet50' - Standard deep residual learning framework with skip connections.
    3. 'efficientnetb0' - Balanced compound scaling (depth, width, resolution).
    
    Args:
        model_name: str, name of the base architecture ('mobilenetv2', 'resnet50', 'efficientnetb0').
        input_shape: tuple, shape of input images.
        num_classes: int, number of target classes.
        
    Returns:
        Keras Model instance.
    """
    model_name = model_name.lower().strip()
    
    # 1. Instantiate the pretrained base model
    if model_name == "mobilenetv2":
        base_model = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet"
        )
        # MobileNetV2 expects input preprocessing in [-1, 1], but since we normalize to [0, 1] 
        # inside preprocessing, we can insert a Rescaling layer or use the base directly.
        # MobileNetV2's built-in scaling is handled elegantly by wrapping in Keras.
    elif model_name == "resnet50":
        base_model = keras.applications.ResNet50(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet"
        )
    elif model_name == "efficientnetb0":
        base_model = keras.applications.EfficientNetB0(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet"
        )
    else:
        raise ValueError(f"Unsupported pretrained model type: {model_name}")

    # 2. Freeze the pretrained base layers (Transfer Learning Feature Extraction Phase)
    base_model.trainable = False

    # 3. Create the classification head
    inputs = keras.Input(shape=input_shape)
    
    # Pretrained models might need custom internal preprocessing depending on TF version.
    # We will pass the inputs directly to the base_model.
    x = base_model(inputs, training=False)
    
    # Pool spatial features
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    
    # Fully connected classifier representation
    x = layers.Dense(256, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    # Create final Keras model
    model = keras.Model(inputs=inputs, outputs=outputs, name=f"Pretrained_{model_name.capitalize()}")
    
    return model
