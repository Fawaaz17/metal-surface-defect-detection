import cv2
import numpy as np
from src import config

def apply_dip_cv_pipeline(image: np.ndarray) -> np.ndarray:
    """
    Applies the DIP and CV pipeline to a single image.
    
    Pipeline Steps:
    1. Input image handling (ensure single-channel grayscale).
    2. Resize to config target shape.
    3. Gaussian Blur (noise reduction).
    4. CLAHE (Contrast Limited Adaptive Histogram Equalization) (DIP feature enhancement).
    5. Morphological Gradient + Sobel Filter (CV edge & shape localization).
    6. Tri-channel synthesis:
       - Channel 0: CLAHE-enhanced grayscale (DIP contrast feature)
       - Channel 1: Morphological Edge-enhanced (CV localized boundaries)
       - Channel 2: Raw normalized grayscale (original texture details)
    7. Normalization: scale each channel to [0.0, 1.0].
    
    Args:
        image: numpy array (grayscale or RGB).
        
    Returns:
        A preprocessed, normalized 3-channel image of shape (224, 224, 3).
    """
    # 1. Convert to grayscale if image is color
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        else:
            gray = image[:, :, 0]
    else:
        gray = image.copy()

    # 2. Resize to 224x224
    gray_resized = cv2.resize(gray, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    # 3. Gaussian Blur to remove sensor high-frequency noise
    blurred = cv2.GaussianBlur(gray_resized, (5, 5), 0)

    # 4. DIP: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_enhanced = clahe.apply(blurred)

    # 5. CV: Morphological Gradient to highlight contours and boundaries (Dilation - Erosion)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph_grad = cv2.morphologyEx(gray_resized, cv2.MORPH_GRADIENT, kernel)
    
    # Apply Sobel edge detection to capture structural cracks/lines
    sobelx = cv2.Sobel(gray_resized, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_resized, cv2.CV_64F, 0, 1, ksize=3)
    sobel_magnitude = np.sqrt(sobelx**2 + sobely**2)
    sobel_normalized = np.uint8(np.clip(sobel_magnitude, 0, 255))
    
    # Combine Morphological Gradient and Sobel edges for strong defect localization
    edge_composite = cv2.addWeighted(morph_grad, 0.5, sobel_normalized, 0.5, 0)

    # 6. Normalization & Tri-channel Synthesis
    # Normalizing each channel to [0.0, 1.0]
    ch0 = gray_enhanced.astype(np.float32) / 255.0     # DIP Contrast Feature
    ch1 = edge_composite.astype(np.float32) / 255.0    # CV Localization Feature
    ch2 = gray_resized.astype(np.float32) / 255.0      # Original Texture Details

    # Stack channels to form (224, 224, 3) input
    tri_channel_image = np.stack([ch0, ch1, ch2], axis=-1)

    return tri_channel_image

def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """
    Loads an image from file and runs it through the DIP + CV preprocessing pipeline.
    
    Args:
        image_path: Absolute path to the image file.
        
    Returns:
        Preprocessed image array of shape (224, 224, 3) ready for the deep learning models.
    """
    # Read image using OpenCV (using IMREAD_GRAYSCALE to avoid channel overhead)
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Failed to read image at: {image_path}")
        
    return apply_dip_cv_pipeline(image)
