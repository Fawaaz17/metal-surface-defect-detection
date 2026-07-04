import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from tensorflow import keras
from src import config
from src.dataset import get_data_loaders

def plot_training_history(history_file_path, output_image_path, model_name):
    """
    Plots training and validation accuracy and loss curves from a saved history JSON file.
    
    Args:
        history_file_path: Path to the JSON file containing history logs.
        output_image_path: Path where the output plot image will be saved.
        model_name: str, name of the model (for the title).
    """
    if not os.path.exists(history_file_path):
        print(f"History file not found at: {history_file_path}, skipping plot.")
        return
        
    with open(history_file_path, "r") as f:
        history = json.load(f)
        
    epochs = range(1, len(history["accuracy"]) + 1)
    
    plt.figure(figsize=(14, 5))
    
    # 1. Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["loss"], "o-", label="Train Loss", color="#D32F2F")
    plt.plot(epochs, history["val_loss"], "s--", label="Val Loss", color="#1976D2")
    plt.title(f"{model_name} - Loss Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    
    # 2. Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["accuracy"], "o-", label="Train Acc", color="#388E3C")
    plt.plot(epochs, history["val_accuracy"], "s--", label="Val Acc", color="#FBC02D")
    plt.title(f"{model_name} - Accuracy Curve", fontsize=12, fontweight="bold")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300)
    plt.close()
    print(f"Saved training history curves to: {output_image_path}")

def generate_confusion_matrix_plot(y_true, y_pred, output_image_path, model_name):
    """
    Plots and saves the confusion matrix heatmap.
    
    Args:
        y_true: np.array of true class indices.
        y_pred: np.array of predicted class indices.
        output_image_path: Path where the output plot will be saved.
        model_name: str, name of the model.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        xticklabels=config.CLASSES, 
        yticklabels=config.CLASSES,
        cbar=True,
        annot_kws={"size": 11, "weight": "bold"}
    )
    plt.title(f"Confusion Matrix - {model_name}", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Predicted Defect", fontsize=11, labelpad=10)
    plt.ylabel("True Defect", fontsize=11, labelpad=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrix to: {output_image_path}")

def evaluate_model(model_name: str, val_loader=None):
    """
    Loads the best checkpoint of a model, runs validation evaluation, 
    computes performance metrics, and plots visualizations.
    
    Args:
        model_name: str, name of the model to evaluate.
        val_loader: MetalDefectSequence, validation data loader.
        
    Returns:
        metrics: dict, computed metrics for the model.
    """
    model_name_clean = model_name.lower().strip()
    checkpoint_path = os.path.join(config.MODELS_OUT_DIR, f"{model_name_clean}_best.keras")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Trained weights checkpoint not found at: {checkpoint_path}")
        
    # 1. Load data if loader is not provided
    if val_loader is None:
        _, val_loader = get_data_loaders(config.TRAIN_DIR, config.VAL_DIR)
        
    # 2. Load model
    print(f"\nLoading weights for evaluation: {checkpoint_path}")
    model = keras.models.load_model(checkpoint_path)
    
    # 3. Generate predictions
    print(f"Generating predictions on validation dataset using {model.name}...")
    
    y_true_list = []
    y_pred_list = []
    
    # Iterate through val loader to keep memory footprint low
    for i in range(len(val_loader)):
        x_batch, y_batch = val_loader[i]
        preds = model.predict(x_batch, verbose=0)
        
        y_true_list.extend(np.argmax(y_batch, axis=1))
        y_pred_list.extend(np.argmax(preds, axis=1))
        
    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    
    # 4. Compute Metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
    
    # Class-wise report
    report = classification_report(
        y_true, 
        y_pred, 
        target_names=config.CLASSES, 
        output_dict=True
    )
    
    print(f"\n==========================================")
    print(f"EVALUATION RESULTS: {model.name}")
    print(f"==========================================")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"==========================================")
    
    # 5. Generate and save plots
    cm_plot_path = os.path.join(config.PLOTS_OUT_DIR, f"{model_name_clean}_confusion_matrix.png")
    generate_confusion_matrix_plot(y_true, y_pred, cm_plot_path, model.name)
    
    history_json_path = os.path.join(config.RESULTS_OUT_DIR, f"{model_name_clean}_history.json")
    curves_plot_path = os.path.join(config.PLOTS_OUT_DIR, f"{model_name_clean}_learning_curves.png")
    plot_training_history(history_json_path, curves_plot_path, model.name)
    
    # Load training time and fine-tuning flag from history file if exists
    training_time_sec = 0.0
    fine_tuned = False
    if os.path.exists(history_json_path):
        try:
            with open(history_json_path, "r") as f:
                hist_data = json.load(f)
                training_time_sec = hist_data.get("training_time_sec", 0.0)
                fine_tuned = hist_data.get("fine_tuned", False)
        except Exception:
            pass
            
    # Assemble final metrics dictionary
    metrics = {
        "model_name": model.name,
        "parameters": model.count_params(),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "training_time_sec": float(training_time_sec),
        "fine_tuned": fine_tuned,
        "class_wise": {cls: report[cls] for cls in config.CLASSES}
    }
    
    # Save evaluation summary to JSON
    summary_json_path = os.path.join(config.RESULTS_OUT_DIR, f"{model_name_clean}_eval_metrics.json")
    with open(summary_json_path, "w") as f:
        json.dump(metrics, f, indent=4)
        
    return metrics

def compare_all_models():
    """
    Triggers evaluation on all models, displays comparative analysis,
    and saves a markdown summary table of results.
    """
    models = ["custom_cnn", "mobilenetv2", "resnet50", "efficientnetb0"]
    all_results = []
    
    _, val_loader = get_data_loaders(config.TRAIN_DIR, config.VAL_DIR)
    
    for model_name in models:
        try:
            res = evaluate_model(model_name, val_loader)
            all_results.append(res)
        except Exception as e:
            print(f"Skipping evaluation for {model_name}: {e}")
            
    if not all_results:
        print("No evaluation results were generated.")
        return
        
    # Generate Markdown comparative analysis table
    md_table = [
        "# Comparative Performance Analysis Table\n",
        "| Architecture | Total Params | Training Time (s) | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]
    
    for res in all_results:
        md_table.append(
            f"| **{res['model_name']}** | {res['parameters']:,} | {res['training_time_sec']:.1f}s | {res['accuracy']:.4f} | {res['precision']:.4f} | {res['recall']:.4f} | {res['f1_score']:.4f} |"
        )
        
    md_content = "\n".join(md_table)
    
    # Save markdown table to results directory
    report_file_path = os.path.join(config.RESULTS_OUT_DIR, "comparative_analysis_report.md")
    with open(report_file_path, "w") as f:
        f.write(md_content)
        
    # Save unified comparisons JSON
    comparisons_json_path = os.path.join(config.RESULTS_OUT_DIR, "all_models_comparisons.json")
    with open(comparisons_json_path, "w") as f:
        json.dump(all_results, f, indent=4)
        
    print(f"\n==============================================================")
    print(f"COMPARATIVE ANALYSIS REPORT GENERATED SUCCESSFULLY")
    print(f"==============================================================")
    print(md_content)
    print(f"==============================================================")
    print(f"Report saved to: {report_file_path}")
    print(f"JSON comparisons saved to: {comparisons_json_path}\n")
