import os
import argparse
from src import config

def main():
    parser = argparse.ArgumentParser(
        description="Comparative Analysis of Deep Learning Models for Automated Metal Surface Defect Detection",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "eval", "compare", "predict"],
        help="Pipeline mode to execute:\n"
             "  train   : Run model training loop\n"
             "  eval    : Evaluate a trained model and output metrics/plots\n"
             "  compare : Evaluate all models and output a comparison analysis markdown table\n"
             "  predict : Predict class and visualize Grad-CAM overlays on a single image"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="custom_cnn",
        choices=["custom_cnn", "mobilenetv2", "resnet50", "efficientnetb0", "all"],
        help="Specify the target architecture (default: custom_cnn)"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
        help=f"Number of training epochs (default: {config.EPOCHS})"
    )
    
    parser.add_argument(
        "--fine_tune",
        action="store_true",
        help="Unfreeze top layers of pretrained models for a fine-tuning stage during training"
    )
    
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to the input image for defect prediction (required for 'predict' mode)"
    )

    args = parser.parse_args()

    # Mode 1: Training Mode
    if args.mode == "train":
        from src.train import train_single_model, train_all_models
        
        if args.model == "all":
            print(f"Starting training pipeline for ALL 4 models...")
            train_all_models(epochs=args.epochs, fine_tune=args.fine_tune)
        else:
            from src.dataset import get_data_loaders
            print(f"Loading datasets...")
            train_loader, val_loader = get_data_loaders(config.TRAIN_DIR, config.VAL_DIR)
            print(f"Starting training pipeline for: {args.model}")
            train_single_model(
                model_name=args.model,
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=args.epochs,
                fine_tune=args.fine_tune
            )
            
    # Mode 2: Evaluation Mode
    elif args.mode == "eval":
        from src.evaluate import evaluate_model
        if args.model == "all":
            print("Error: For evaluation mode, specify a single model or use --mode compare to run all.")
            return
        print(f"Evaluating trained weights for: {args.model}")
        evaluate_model(model_name=args.model)
        
    # Mode 3: Compare Mode
    elif args.mode == "compare":
        from src.evaluate import compare_all_models
        print("Starting comparative evaluation on all trained models...")
        compare_all_models()
        
    # Mode 4: Prediction Mode
    elif args.mode == "predict":
        if not args.image:
            print("Error: --image path must be specified when using --mode predict.")
            return
        if not os.path.exists(args.image):
            print(f"Error: Specified image path does not exist: {args.image}")
            return
        if args.model == "all":
            print("Error: For prediction mode, specify a single model (e.g. --model custom_cnn).")
            return
            
        from src.predict import MetalDefectPredictor
        print(f"Initializing predictor for model: {args.model}")
        predictor = MetalDefectPredictor(args.model)
        
        print(f"Running inference on image: {args.image}")
        pred_cls, confidence, dashboard_path = predictor.predict_and_visualize(args.image)
        
        print(f"\n==========================================")
        print(f"INFERENCE RESULTS")
        print(f"==========================================")
        print(f"File:       {os.path.basename(args.image)}")
        print(f"Prediction: {pred_cls.upper()}")
        print(f"Confidence: {confidence*100:.2f}%")
        print(f"Dashboard:  {dashboard_path}")
        print(f"==========================================\n")

if __name__ == "__main__":
    main()
