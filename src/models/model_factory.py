from tensorflow import keras
from src import config
from src.models.custom_cnn import build_custom_cnn
from src.models.pretrained_models import build_pretrained_model

def get_model(model_name: str, input_shape=config.INPUT_SHAPE, num_classes=len(config.CLASSES), learning_rate=config.DEFAULT_LR):
    """
    Unified entry point to construct, compile, and return any of the four models.
    
    Models:
    - 'custom_cnn': From-scratch convolutional neural network.
    - 'mobilenetv2': Pretrained MobileNetV2 base + classifier head.
    - 'resnet50': Pretrained ResNet50 base + classifier head.
    - 'efficientnetb0': Pretrained EfficientNetB0 base + classifier head.
    
    All models are compiled with the Adam optimizer, Categorical Crossentropy loss,
    and metrics (Accuracy, Precision, Recall).
    
    Args:
        model_name: str, identifier of the model.
        input_shape: tuple, shape of input images.
        num_classes: int, number of target classes.
        learning_rate: float, learning rate for the optimizer.
        
    Returns:
        Compiled Keras Model instance.
    """
    model_name_lower = model_name.lower().strip()
    
    # 1. Build the network structure
    if model_name_lower == "custom_cnn":
        model = build_custom_cnn(input_shape=input_shape, num_classes=num_classes)
    elif model_name_lower in ["mobilenetv2", "resnet50", "efficientnetb0"]:
        model = build_pretrained_model(model_name_lower, input_shape=input_shape, num_classes=num_classes)
    else:
        raise ValueError(f"Invalid model name: {model_name}. Choose from 'custom_cnn', 'mobilenetv2', 'resnet50', 'efficientnetb0'.")
    
    # 2. Compile model with Adam optimizer and standard multiclass metrics
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall")
        ]
    )
    
    print(f"Initialized & Compiled Model: {model.name}")
    print(f"Total Parameters: {model.count_params():,}")
    
    return model
