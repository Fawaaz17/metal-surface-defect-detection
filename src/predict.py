import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from src import config
from src.preprocessing import load_and_preprocess_image
from src.gradcam import save_and_overlay_gradcam

class MetalDefectPredictor:
    """
    Inference helper class to load trained models and predict metal defects on new image inputs.
    """
    def __init__(self, model_name: str):
        self.model_name = model_name.lower().strip()
        self.checkpoint_path = os.path.join(config.MODELS_OUT_DIR, f"{self.model_name}_best.keras")
        
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Model checkpoint not found at: {self.checkpoint_path}. Train the model first.")
            
        print(f"Loading predictor weights for {model_name}...")
        self.model = keras.models.load_model(self.checkpoint_path)
        
    def predict_image(self, image_path: str):
        """
        Runs complete inference pipeline on a single image.
        
        Args:
            image_path: str, path to the image file.
            
        Returns:
            predicted_class: str, defect name.
            confidence: float, classification probability (0 to 1).
            preprocessed_img: np.ndarray, the (224, 224, 3) preprocessed image.
        """
        # Load and preprocess image (DIP + CV channels)
        preprocessed_img = load_and_preprocess_image(image_path)
        
        # Format for Keras (1, 224, 224, 3)
        input_tensor = np.expand_dims(preprocessed_img, axis=0)
        
        # Predict class distribution
        predictions = self.model.predict(input_tensor, verbose=0)
        pred_idx = np.argmax(predictions[0])
        
        predicted_class = config.CLASSES[pred_idx]
        confidence = float(predictions[0][pred_idx])
        
        return predicted_class, confidence, preprocessed_img

    def predict_and_visualize(self, image_path: str, save_dir=config.PREDICTIONS_OUT_DIR):
        """
        Runs inference, generates a dashboard containing preprocessed channels, 
        prediction details, and Grad-CAM overlay heatmap.
        
        Args:
            image_path: str, path to the image file.
            save_dir: str, directory where the visualization dashboard is saved.
        """
        # 1. Get predictions and preprocessed channels
        predicted_class, confidence, preprocessed_img = self.predict_image(image_path)
        
        # Extract channels to show DIP + CV outputs
        ch0_clahe = preprocessed_img[:, :, 0]
        ch1_edges = preprocessed_img[:, :, 1]
        ch2_original = preprocessed_img[:, :, 2]
        
        # 2. Setup output naming
        file_basename = os.path.basename(image_path)
        name_no_ext, _ = os.path.splitext(file_basename)
        dashboard_filename = f"{self.model_name}_prediction_dashboard_{name_no_ext}.png"
        dashboard_path = os.path.join(save_dir, dashboard_filename)
        
        # 3. Create a multi-plot layout
        fig = plt.figure(figsize=(15, 10))
        
        # Plot 1: Raw Original Image
        original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        ax0 = fig.add_subplot(2, 3, 1)
        ax0.imshow(original_img, cmap="gray")
        ax0.set_title("1. Original Image (Raw Input)", fontweight="bold")
        ax0.axis("off")
        
        # Plot 2: Channel 0 (DIP CLAHE Contrast)
        ax1 = fig.add_subplot(2, 3, 2)
        ax1.imshow(ch0_clahe, cmap="gray")
        ax1.set_title("2. DIP: CLAHE Enhancement\n(Contrast equalization)", fontweight="bold")
        ax1.axis("off")
        
        # Plot 3: Channel 1 (CV Edges Morphology)
        ax2 = fig.add_subplot(2, 3, 3)
        ax2.imshow(ch1_edges, cmap="hot")
        ax2.set_title("3. CV: Edge & Shape Morph\n(Localizes boundaries)", fontweight="bold")
        ax2.axis("off")
        
        # Plot 4: Grad-CAM Output
        gradcam_temp_path = os.path.join(save_dir, f"_temp_gradcam_{name_no_ext}.png")
        try:
            # Generate and save temporary Grad-CAM overlay
            save_and_overlay_gradcam(image_path, preprocessed_img, self.model, gradcam_temp_path, alpha=0.45)
            gradcam_img = cv2.imread(gradcam_temp_path)
            gradcam_img = cv2.cvtColor(gradcam_img, cv2.COLOR_BGR2RGB)
            
            ax3 = fig.add_subplot(2, 3, (4, 5))
            ax3.imshow(gradcam_img)
            ax3.set_title(f"4. Grad-CAM Defect Localization Overlay ({self.model_name})", fontweight="bold", color="darkred")
            ax3.axis("off")
            
            # Clean up temp file
            if os.path.exists(gradcam_temp_path):
                os.remove(gradcam_temp_path)
        except Exception as e:
            print(f"Could not generate Grad-CAM overlay for dashboard: {e}")
            ax3 = fig.add_subplot(2, 3, (4, 5))
            ax3.text(0.5, 0.5, f"Grad-CAM Failed:\n{e}", ha="center", va="center")
            ax3.axis("off")
            
        # Plot 5: Summary metrics display panel
        ax4 = fig.add_subplot(2, 3, 6)
        ax4.axis("off")
        
        true_label = os.path.basename(os.path.dirname(image_path))
        is_correct = true_label.lower().strip() == predicted_class.lower().strip()
        status_color = "green" if is_correct else "red"
        status_text = "CORRECT CLASSIFICATION" if is_correct else "MISCLASSIFICATION"
        
        text_content = (
            f"  INFERENCE REPORT\n"
            f"  -------------------------\n\n"
            f"  Model:   {self.model.name}\n\n"
            f"  True Label:  {true_label.upper()}\n\n"
            f"  Predicted:   {predicted_class.upper()}\n\n"
            f"  Confidence:  {confidence*100:.2f}%\n\n"
            f"  Decision:    {status_text}\n"
        )
        
        ax4.text(
            0.1, 0.8, text_content, 
            fontsize=12, fontweight="bold", 
            family="monospace", ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F5F5F5", edgecolor="gray")
        )
        
        ax4.text(
            0.1, 0.15, status_text, 
            fontsize=14, fontweight="bold", 
            color=status_color, family="sans-serif", ha="left", va="top"
        )

        plt.suptitle(
            f"Metal Surface Defect Detection Dashboard\nModel: {self.model.name} | Image: {file_basename}", 
            fontsize=16, fontweight="bold", y=0.98
        )
        
        plt.tight_layout()
        plt.savefig(dashboard_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Inference dashboard generated at: {dashboard_path}")
        return predicted_class, confidence, dashboard_path
