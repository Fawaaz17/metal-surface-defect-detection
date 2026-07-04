import os
import json
import time
import numpy as np
from tensorflow import keras
from src import config
from src.dataset import get_data_loaders
from src.models.model_factory import get_model

def train_single_model(model_name: str, train_loader, val_loader, epochs=config.EPOCHS, fine_tune=False):
    """
    Trains a single model (either Custom CNN or Pretrained) and saves weights + training logs.
    
    Args:
        model_name: str, name of the model ('custom_cnn', 'mobilenetv2', 'resnet50', 'efficientnetb0')
        train_loader: MetalDefectSequence, generator for training data
        val_loader: MetalDefectSequence, generator for validation data
        epochs: int, number of training epochs
        fine_tune: bool, if True, unfreezes top layers of pretrained models for a fine-tuning stage
        
    Returns:
        history_dict: dict, dictionary containing loss and metric values across training epochs
    """
    model_name_clean = model_name.lower().strip()
    
    # 1. Initialize model
    model = get_model(model_name_clean, learning_rate=config.DEFAULT_LR)
    
    # 2. Define path for best model checkpoint
    checkpoint_path = os.path.join(config.MODELS_OUT_DIR, f"{model_name_clean}_best.keras")
    
    # 3. Configure callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.PLATEAU_REDUCTION_FACTOR,
            patience=config.PLATEAU_PATIENCE,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # 4. Phase 1: Standard Training
    print(f"\n==================================================")
    print(f"Starting Phase 1 Training: {model.name}")
    print(f"==================================================")
    
    start_time = time.time()
    
    history = model.fit(
        train_loader,
        validation_data=val_loader,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    
    phase1_time = time.time() - start_time
    print(f"Finished Phase 1 Training in {phase1_time:.2f} seconds.")
    
    history_dict = {k: [float(val) for val in v] for k, v in history.history.items()}
    history_dict["training_time_sec"] = phase1_time
    history_dict["fine_tuned"] = False
    
    # 5. Phase 2: Fine-Tuning (only for pretrained transfer learning models if requested)
    if fine_tune and model_name_clean != "custom_cnn":
        print(f"\n==================================================")
        print(f"Starting Phase 2 Fine-Tuning: {model.name}")
        print(f"==================================================")
        
        # Unfreeze the base model layer inside our Model structure
        # In our builder, inputs -> base_model -> classifier. The base model is the second layer.
        base_model_layer = None
        for layer in model.layers:
            if isinstance(layer, keras.Model) or "base" in layer.name or "mobilenet" in layer.name or "resnet" in layer.name or "efficientnet" in layer.name:
                base_model_layer = layer
                break
                
        if base_model_layer is not None:
            # Unfreeze base model
            base_model_layer.trainable = True
            
            # For stable fine-tuning, freeze all but the top 20 layers of the base model
            # This retains early general features and adapts specific late features to NEU dataset
            fine_tune_at = max(0, len(base_model_layer.layers) - 20)
            for layer in base_model_layer.layers[:fine_tune_at]:
                layer.trainable = False
                
            # Recompile with a very low learning rate
            optimizer = keras.optimizers.Adam(learning_rate=config.FINE_TUNE_LR)
            model.compile(
                optimizer=optimizer,
                loss="categorical_crossentropy",
                metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")]
            )
            
            fine_tune_checkpoint_path = os.path.join(config.MODELS_OUT_DIR, f"{model_name_clean}_finetuned_best.keras")
            
            ft_callbacks = [
                keras.callbacks.ModelCheckpoint(
                    filepath=fine_tune_checkpoint_path,
                    monitor="val_loss",
                    save_best_only=True,
                    verbose=1
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=3,
                    restore_best_weights=True,
                    verbose=1
                )
            ]
            
            ft_start_time = time.time()
            ft_history = model.fit(
                train_loader,
                validation_data=val_loader,
                epochs=min(10, epochs // 2),  # Fine-tune for fewer epochs
                callbacks=ft_callbacks,
                verbose=1
            )
            ft_time = time.time() - ft_start_time
            print(f"Finished Fine-Tuning in {ft_time:.2f} seconds.")
            
            # Merge histories
            for key in ft_history.history:
                if key in history_dict:
                    history_dict[key].extend([float(val) for val in ft_history.history[key]])
            
            history_dict["training_time_sec"] += ft_time
            history_dict["fine_tuned"] = True
            
            # Copy finetuned best weights back to the standard checkpoint path
            if os.path.exists(fine_tune_checkpoint_path):
                model.load_weights(fine_tune_checkpoint_path)
                model.save(checkpoint_path)
                
    # 6. Save history logs to file
    history_file_path = os.path.join(config.RESULTS_OUT_DIR, f"{model_name_clean}_history.json")
    with open(history_file_path, "w") as f:
        json.dump(history_dict, f, indent=4)
        
    print(f"Saved training history logs to: {history_file_path}")
    return history_dict

def train_all_models(epochs=config.EPOCHS, fine_tune=False):
    """
    Trains all four models sequentially and saves histories.
    """
    # Initialize generators
    train_loader, val_loader = get_data_loaders(config.TRAIN_DIR, config.VAL_DIR)
    
    models_to_train = ["custom_cnn", "mobilenetv2", "resnet50", "efficientnetb0"]
    all_histories = {}
    
    for model_name in models_to_train:
        print(f"\n\n##################################################")
        print(f"TRAINING MODEL: {model_name.upper()}")
        print(f"##################################################")
        
        try:
            history = train_single_model(model_name, train_loader, val_loader, epochs=epochs, fine_tune=fine_tune)
            all_histories[model_name] = history
        except Exception as e:
            print(f"Failed to train {model_name}: {e}")
            
    print("\nTraining completed for all models.")
    return all_histories
