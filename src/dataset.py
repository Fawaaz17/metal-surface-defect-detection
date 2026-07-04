import os
import random
import cv2
import numpy as np
from tensorflow import keras
from src import config
from src.preprocessing import load_and_preprocess_image

def scan_dataset(dir_path):
    """
    Scans the directory for images and returns image paths and labels.
    Expected folder structure: dir_path/class_name/image_files
    
    Args:
        dir_path: Path to train or validation folder containing class subfolders.
        
    Returns:
        file_paths: List of absolute file paths to images.
        labels: List of one-hot encoded label arrays.
    """
    file_paths = []
    labels = []
    
    # Map class name to integer index
    class_to_idx = {cls: idx for idx, cls in enumerate(config.CLASSES)}
    num_classes = len(config.CLASSES)

    for class_name in config.CLASSES:
        class_folder = os.path.join(dir_path, class_name)
        if not os.path.isdir(class_folder):
            print(f"Warning: Directory not found: {class_folder}")
            continue
            
        for file_name in os.listdir(class_folder):
            # Check for common image formats
            if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                file_path = os.path.join(class_folder, file_name)
                file_paths.append(file_path)
                
                # Create one-hot encoded label
                one_hot = np.zeros(num_classes, dtype=np.float32)
                one_hot[class_to_idx[class_name]] = 1.0
                labels.append(one_hot)
                
    return file_paths, labels

class MetalDefectSequence(keras.utils.Sequence):
    """
    Custom Keras Sequence for memory-efficient batch data generation.
    Integrates the custom OpenCV DIP + CV preprocessing pipeline and custom augmentations.
    """
    def __init__(self, file_paths, labels, batch_size=config.BATCH_SIZE, augment=False, shuffle=True):
        self.file_paths = file_paths
        self.labels = labels
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.indexes = np.arange(len(self.file_paths))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.file_paths) / self.batch_size))

    def on_epoch_end(self):
        """Shuffle indices at the end of each epoch."""
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        """Generate one batch of data."""
        # Get indices for the current batch
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, len(self.file_paths))
        batch_indexes = self.indexes[start_idx:end_idx]

        batch_x = []
        batch_y = []

        for idx in batch_indexes:
            img_path = self.file_paths[idx]
            label = self.labels[idx]
            
            try:
                # Load and apply DIP+CV pipeline
                img = load_and_preprocess_image(img_path)
                
                # Apply data augmentation if in training mode
                if self.augment:
                    img = self._apply_augmentation(img)
                    
                batch_x.append(img)
                batch_y.append(label)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
                continue

        return np.array(batch_x, dtype=np.float32), np.array(batch_y, dtype=np.float32)

    def _apply_augmentation(self, img: np.ndarray) -> np.ndarray:
        """
        Applies OpenCV-based data augmentation to a preprocessed 3-channel image.
        
        Args:
            img: Preprocessed 3-channel image of shape (224, 224, 3)
            
        Returns:
            Augmented image of same shape.
        """
        augmented = img.copy()
        
        # 1. Random Horizontal Flip (50% probability)
        if random.random() > 0.5:
            augmented = cv2.flip(augmented, 1)

        # 2. Random Vertical Flip (50% probability)
        if random.random() > 0.5:
            augmented = cv2.flip(augmented, 0)

        # 3. Random Rotation (50% probability, range -15 to 15 degrees)
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            h, w = augmented.shape[:2]
            center = (w // 2, h // 2)
            rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            augmented = cv2.warpAffine(augmented, rot_matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)

        # 4. Random Zoom (30% probability, scale factor [0.95, 1.05])
        if random.random() > 0.7:
            scale = random.uniform(0.95, 1.05)
            h, w = augmented.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            resized = cv2.resize(augmented, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            
            if scale < 1.0:
                # Pad back to original dimensions
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                augmented = cv2.copyMakeBorder(
                    resized, 
                    pad_h, h - new_h - pad_h, 
                    pad_w, w - new_w - pad_w, 
                    cv2.BORDER_REFLECT_101
                )
            else:
                # Crop back to original dimensions
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                augmented = resized[start_h:start_h + h, start_w:start_w + w]

        return augmented

def get_data_loaders(train_dir, val_dir, batch_size=config.BATCH_SIZE):
    """
    Creates and returns training and validation data loaders.
    
    Args:
        train_dir: Path to training images.
        val_dir: Path to validation images.
        batch_size: Size of batches.
        
    Returns:
        train_loader, val_loader
    """
    train_paths, train_labels = scan_dataset(train_dir)
    val_paths, val_labels = scan_dataset(val_dir)
    
    print(f"Dataset Scan Complete:")
    print(f"  Training samples: {len(train_paths)}")
    print(f"  Validation samples: {len(val_paths)}")
    
    train_loader = MetalDefectSequence(
        train_paths, train_labels, batch_size=batch_size, augment=True, shuffle=True
    )
    val_loader = MetalDefectSequence(
        val_paths, val_labels, batch_size=batch_size, augment=False, shuffle=False
    )
    
    return train_loader, val_loader
