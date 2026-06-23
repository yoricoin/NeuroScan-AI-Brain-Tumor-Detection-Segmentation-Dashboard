import os
import json
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Set visible devices to GPU with memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print(">> GPU configuration initialized.")
    except Exception as e:
        print(f">> GPU Init Warning: {e}")

# COCO Dataset Parser (same as train scripts)
def load_coco_dataset(dataset_dir, target_size=(128, 128)):
    images_dir = dataset_dir
    annotations_file = os.path.join(dataset_dir, "_annotations.coco.json")
    
    if not os.path.exists(annotations_file):
        raise FileNotFoundError(f"Annotations file not found: {annotations_file}")

    with open(annotations_file, "r") as f:
        coco_data = json.load(f)

    images_metadata = {img["id"]: img for img in coco_data["images"]}
    
    annotations_by_image = {}
    for ann in coco_data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)

    X_data = []
    y_data = []

    print(f">> Parsing annotations from {annotations_file}...")
    for img_id, img_info in images_metadata.items():
        img_path = os.path.join(images_dir, img_info["file_name"])
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        h_orig, w_orig = img.shape[:2]

        mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        if img_id in annotations_by_image:
            for ann in annotations_by_image[img_id]:
                if "segmentation" in ann:
                    for seg in ann["segmentation"]:
                        if len(seg) >= 6:
                            poly = np.array(seg).reshape((-1, 2)).astype(np.int32)
                            cv2.fillPoly(mask, [poly], 1)

        img_resized = cv2.resize(img, target_size)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        mask_resized = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
        mask_expanded = np.expand_dims(mask_resized, axis=-1)

        X_data.append(img_rgb.astype(np.float32) / 255.0)
        y_data.append(mask_expanded.astype(np.float32))

    return np.array(X_data), np.array(y_data)

def main():
    base_dataset_path = "brain tumor.v1i.coco (3)/brain tumor.v1i.coco"
    valid_dir = os.path.join(base_dataset_path, "valid")
    
    if not os.path.exists(valid_dir):
        print(f"Error: Validation directory '{valid_dir}' not found. Check path.")
        return

    # 1. Load data
    print(">> Loading validation dataset...")
    X_val, y_val = load_coco_dataset(valid_dir)
    print(f">> Loaded {X_val.shape[0]} validation images.")

    # 2. Load models
    simple_model_path = "model.h5"
    unet_plus_model_path = "model_unet_plus.h5"
    
    print(">> Loading models...")
    models = {}
    if os.path.exists(simple_model_path):
        models['U-Net'] = tf.keras.models.load_model(simple_model_path, compile=False)
        print(">> Standard U-Net loaded.")
    else:
        print(f">> Warning: '{simple_model_path}' not found.")
        
    if os.path.exists(unet_plus_model_path):
        models['U-Net++'] = tf.keras.models.load_model(unet_plus_model_path, compile=False)
        print(">> U-Net++ loaded.")
    else:
        print(f">> Warning: '{unet_plus_model_path}' not found.")

    if not models:
        print(">> Error: No models loaded. Please build and train models first.")
        return

    # Create output directory for plots
    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    
    static_plots_dir = os.path.join("dashboard", "static", "plots")
    os.makedirs(static_plots_dir, exist_ok=True)

    # 3. Evaluate models
    results = {}
    for name, model in models.items():
        print(f">> Evaluating model: {name}...")
        # Predict on all validation images
        preds = model.predict(X_val, batch_size=16) # shape (N, 128, 128, 1)
        
        # We flatten masks and predictions to evaluate pixel-by-pixel metrics
        y_true_flat = y_val.flatten()
        y_pred_flat = preds.flatten()
        
        # Calculate curves for different thresholds
        thresholds = np.linspace(0.05, 0.95, 19)
        precisions = []
        recalls = []
        f1_scores = []
        
        for t in thresholds:
            pred_bin = (y_pred_flat > t).astype(np.uint8)
            
            tp = np.sum((pred_bin == 1) & (y_true_flat == 1))
            fp = np.sum((pred_bin == 1) & (y_true_flat == 0))
            fn = np.sum((pred_bin == 0) & (y_true_flat == 1))
            
            p = tp / (tp + fp + 1e-8)
            r = tp / (tp + fn + 1e-8)
            f1 = 2 * p * r / (p + r + 1e-8)
            
            precisions.append(p)
            recalls.append(r)
            f1_scores.append(f1)
            
        # Metrics at default threshold = 0.5
        pred_bin_50 = (y_pred_flat > 0.5).astype(np.uint8)
        tp = np.sum((pred_bin_50 == 1) & (y_true_flat == 1))
        fp = np.sum((pred_bin_50 == 1) & (y_true_flat == 0))
        fn = np.sum((pred_bin_50 == 0) & (y_true_flat == 1))
        tn = np.sum((pred_bin_50 == 0) & (y_true_flat == 0))
        
        dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
        
        # Normalize confusion matrix
        total_pos = tp + fn
        total_neg = tn + fp
        
        sensibility = tp / (total_pos + 1e-8) # Recall
        specificity = tn / (total_neg + 1e-8)
        
        cm_norm = np.array([
            [tn / (total_neg + 1e-8), fp / (total_neg + 1e-8)],
            [fn / (total_pos + 1e-8), tp / (total_pos + 1e-8)]
        ])
        
        results[name] = {
            'thresholds': thresholds,
            'precisions': precisions,
            'recalls': recalls,
            'f1_scores': f1_scores,
            'dice': dice,
            'iou': iou,
            'accuracy': accuracy,
            'cm': cm_norm
        }

    # 4. Generate plots
    # Plot 1: Comparison Bar Chart (Dice, IoU, Accuracy)
    plt.figure(figsize=(8, 5))
    x_indices = np.arange(3)
    bar_width = 0.35
    
    for i, (name, res) in enumerate(results.items()):
        plt.bar(x_indices + i*bar_width, [res['dice']*100, res['iou']*100, res['accuracy']*100], 
                bar_width, label=name, alpha=0.85)
        
    plt.xticks(x_indices + bar_width/2, ['Dice Coefficient (%)', 'IoU Coefficient (%)', 'Pixel Accuracy (%)'])
    plt.ylabel('Score (%)')
    plt.title('Clinical Metrics Comparison (Threshold = 0.5)')
    plt.ylim(50, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_comparison.png'), dpi=150)
    plt.savefig(os.path.join(static_plots_dir, 'metrics_comparison.png'), dpi=150)
    plt.close()
    print(">> Saved metrics_comparison.png")

    # Plot 2: F1 vs Confidence Threshold
    plt.figure(figsize=(7, 5))
    for name, res in results.items():
        plt.plot(res['thresholds'], res['f1_scores'], marker='o', linewidth=2, label=f"{name} (Best F1: {max(res['f1_scores']):.3f})")
    plt.xlabel('Confidence Threshold')
    plt.ylabel('F1 Score / Dice')
    plt.title('F1-Confidence Curves')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'f1_confidence_curves.png'), dpi=150)
    plt.savefig(os.path.join(static_plots_dir, 'f1_confidence_curves.png'), dpi=150)
    plt.close()
    print(">> Saved f1_confidence_curves.png")

    # Plot 3: Precision-Recall Curve
    plt.figure(figsize=(7, 5))
    for name, res in results.items():
        plt.plot(res['recalls'], res['precisions'], marker='x', linewidth=2, label=name)
    plt.xlabel('Recall (Sensitivity)')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'precision_recall_curves.png'), dpi=150)
    plt.savefig(os.path.join(static_plots_dir, 'precision_recall_curves.png'), dpi=150)
    plt.close()
    print(">> Saved precision_recall_curves.png")

    # Plot 4: Confusion Matrices
    fig, axes = plt.subplots(1, len(results), figsize=(10, 4.5))
    if len(results) == 1:
        axes = [axes]
        
    for idx, (name, res) in enumerate(results.items()):
        ax = axes[idx]
        im = ax.imshow(res['cm'], cmap='Blues', vmin=0, vmax=1)
        ax.set_title(f'Confusion Matrix: {name}')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Healthy', 'Tumor'])
        ax.set_yticklabels(['Healthy', 'Tumor'])
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        
        # Add labels
        for i in range(2):
            for j in range(2):
                color = "white" if res['cm'][i, j] > 0.5 else "black"
                ax.text(j, i, f"{res['cm'][i, j]*100:.1f}%", ha="center", va="center", color=color, fontweight='bold')
                
    fig.subplots_adjust(right=0.8)
    cbar_ax = fig.add_axes([0.85, 0.15, 0.03, 0.7])
    fig.colorbar(im, cax=cbar_ax)
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=150)
    plt.savefig(os.path.join(static_plots_dir, 'confusion_matrices.png'), dpi=150)
    plt.close()
    print(">> Saved confusion_matrices.png")
    
    print("\n>> All clinical report graphs generated successfully and saved in both 'plots/' and 'dashboard/static/plots/' directories!")

if __name__ == "__main__":
    main()
