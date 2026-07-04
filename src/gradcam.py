import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from src import config

def get_gradcam_model_spec(model):
    """
    Identifies the last convolutional layer and base model layer name.
    
    Args:
        model: Keras Model instance.
        
    Returns:
        last_conv_name: str, name of the last Conv2D layer.
        base_layer_name: str, name of the base model layer (None if flat model).
    """
    model_name = model.name.lower()
    
    if "custom" in model_name:
        # Flat model: find the last Conv2D layer in the sequential list
        for layer in reversed(model.layers):
            if isinstance(layer, keras.layers.Conv2D):
                return layer.name, None
        raise ValueError("No Conv2D layer found in the Custom CNN model.")
        
    # Pretrained models are structured as: inputs -> base_model -> head_layers
    # We identify the base model layer first
    base_layer_name = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) or any(name in layer.name.lower() for name in ["mobilenet", "resnet", "efficientnet"]):
            base_layer_name = layer.name
            break
            
    if base_layer_name is None:
        raise ValueError(f"Could not identify the pretrained base model layer in: {model.name}")
        
    # Map model type to its standard last Conv2D layer name
    if "mobilenet" in model_name:
        return "Conv_1", base_layer_name
    elif "resnet" in model_name:
        return "conv5_block3_3_conv", base_layer_name
    elif "efficientnet" in model_name:
        return "top_conv", base_layer_name
    else:
        raise ValueError(f"Unknown model name pattern: {model.name}")

def generate_gradcam_heatmap(img_array, model, last_conv_layer_name, base_layer_name=None):
    """
    Computes the Grad-CAM heatmap for a given input image and model.
    
    Args:
        img_array: np.ndarray, preprocessed image of shape (1, 224, 224, 3).
        model: Keras Model instance.
        last_conv_layer_name: str, name of the last Conv2D layer.
        base_layer_name: str, name of the base model layer (for transfer learning).
        
    Returns:
        heatmap: np.ndarray, 2D float heatmap normalized to [0, 1].
    """
    # 1. Flat model case (e.g. Custom CNN)
    if base_layer_name is None:
        grad_model = keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            # Find class index with highest prediction probability
            top_class_idx = tf.argmax(predictions[0])
            loss = predictions[:, top_class_idx]
            
        # Compute gradients of the loss with respect to last conv layer feature maps
        grads = tape.gradient(loss, conv_outputs)
        
    # 2. Transfer Learning case (nested pretrained base)
    else:
        base_model = model.get_layer(base_layer_name)
        last_conv_layer = base_model.get_layer(last_conv_layer_name)
        
        # Build submodel for base layer outputting last conv activation & final base features
        base_grad_model = keras.Model(
            inputs=base_model.inputs,
            outputs=[last_conv_layer.output, base_model.output]
        )
        
        # Extract classification head layers from main model
        # Find index of base model layer
        base_idx = -1
        for idx, layer in enumerate(model.layers):
            if layer.name == base_layer_name:
                base_idx = idx
                break
        head_layers = model.layers[base_idx + 1:]
        
        with tf.GradientTape() as tape:
            conv_outputs, base_outputs = base_grad_model(img_array)
            # Pass base outputs through the head layers to get predictions
            x = base_outputs
            for layer in head_layers:
                x = layer(x, training=False)
            predictions = x
            
            top_class_idx = tf.argmax(predictions[0])
            loss = predictions[:, top_class_idx]
            
        grads = tape.gradient(loss, conv_outputs)

    # 3. Global average pool gradients to get layer weights
    # Shape of grads: (1, H, W, C) -> pooled_grads shape: (C,)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # 4. Multiply each channel in feature map by its pooled gradient weight
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # 5. Apply ReLU activation to keep only positive contributions, and normalize to [0, 1]
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
        
    return heatmap.numpy()

def save_and_overlay_gradcam(original_img_path, preprocessed_img, model, output_path, alpha=0.4):
    """
    Generates Grad-CAM heatmap, overlays it on the raw grayscale image, 
    and saves the visualization side-by-side (Original vs. Grad-CAM).
    
    Args:
        original_img_path: str, path to the raw input image.
        preprocessed_img: np.ndarray, preprocessed image of shape (224, 224, 3).
        model: Keras Model instance.
        output_path: str, output path to save the final visualization plot.
        alpha: float, opacity of the overlay heatmap.
    """
    # Load original image in color for plotting and overlay
    original_img = cv2.imread(original_img_path)
    if original_img is None:
        raise ValueError(f"Failed to read image at: {original_img_path}")
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    # Expand dims for batch prediction (1, 224, 224, 3)
    img_tensor = np.expand_dims(preprocessed_img, axis=0)
    
    # Make predictions to get class labels
    preds = model.predict(img_tensor, verbose=0)
    pred_idx = np.argmax(preds[0])
    pred_class = config.CLASSES[pred_idx]
    confidence = preds[0][pred_idx] * 100
    
    # Get model specs for Grad-CAM
    last_conv_name, base_layer_name = get_gradcam_model_spec(model)
    
    # Generate Heatmap
    heatmap = generate_gradcam_heatmap(img_tensor, model, last_conv_name, base_layer_name)
    
    # Resize heatmap to match original image size
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    
    # Apply JET color map to the normalized heatmap
    heatmap_colored = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay the heatmap on the original color image
    overlay_img = cv2.addWeighted(heatmap_colored, alpha, original_img, 1 - alpha, 0)
    
    # Create Side-by-Side Plot using Matplotlib
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    axes[0].imshow(original_img)
    axes[0].set_title(f"Original Image\n(True: {os.path.basename(os.path.dirname(original_img_path))})", fontsize=11, fontweight="bold")
    axes[0].axis("off")
    
    axes[1].imshow(overlay_img)
    axes[1].set_title(f"Grad-CAM Heatmap ({model.name})\nPred: {pred_class} ({confidence:.2f}%)", fontsize=11, fontweight="bold", color="darkred")
    axes[1].axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"Grad-CAM overlay saved successfully to: {output_path}")
    return pred_class, confidence
