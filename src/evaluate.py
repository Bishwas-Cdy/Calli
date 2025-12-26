"""
Evaluation script with comprehensive metrics
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, precision_recall_fscore_support
)
import torch
from tqdm import tqdm

from config import MODELS_DIR, OUTPUTS_DIR, NUM_CLASSES
from data_loader import get_data_loaders
from models import get_model


def evaluate_model(model, dataloader, device):
    """
    Evaluate model and return predictions and labels
    
    Returns:
        all_preds: Predicted labels
        all_labels: True labels
        all_probs: Prediction probabilities
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def calculate_top_k_accuracy(probs, labels, k=5):
    """Calculate top-k accuracy"""
    top_k_preds = np.argsort(probs, axis=1)[:, -k:]
    correct = 0
    for i, label in enumerate(labels):
        if label in top_k_preds[i]:
            correct += 1
    return 100.0 * correct / len(labels)


def plot_confusion_matrix(cm, model_name, save_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', square=True, 
                xticklabels=range(1, NUM_CLASSES + 1),
                yticklabels=range(1, NUM_CLASSES + 1))
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, pad=20)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.ylabel('True Class', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Saved confusion matrix to {save_path}")


def plot_per_class_metrics(precision, recall, f1, model_name, save_path):
    """Plot per-class precision, recall, F1-score"""
    classes = list(range(1, NUM_CLASSES + 1))
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    
    # Precision
    axes[0].bar(classes, precision, color='steelblue', alpha=0.7)
    axes[0].axhline(y=np.mean(precision), color='r', linestyle='--', label=f'Mean: {np.mean(precision):.3f}')
    axes[0].set_title(f'Per-Class Precision - {model_name}', fontsize=14)
    axes[0].set_ylabel('Precision', fontsize=12)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Recall
    axes[1].bar(classes, recall, color='green', alpha=0.7)
    axes[1].axhline(y=np.mean(recall), color='r', linestyle='--', label=f'Mean: {np.mean(recall):.3f}')
    axes[1].set_title(f'Per-Class Recall - {model_name}', fontsize=14)
    axes[1].set_ylabel('Recall', fontsize=12)
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # F1-Score
    axes[2].bar(classes, f1, color='orange', alpha=0.7)
    axes[2].axhline(y=np.mean(f1), color='r', linestyle='--', label=f'Mean: {np.mean(f1):.3f}')
    axes[2].set_title(f'Per-Class F1-Score - {model_name}', fontsize=14)
    axes[2].set_xlabel('Class', fontsize=12)
    axes[2].set_ylabel('F1-Score', fontsize=12)
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" Saved per-class metrics to {save_path}")


def comprehensive_evaluation(model_name: str, split: str = 'test'):
    """
    Comprehensive evaluation with all metrics
    
    Args:
        model_name: Name of the model to evaluate
        split: Which split to evaluate ('val' or 'test')
    """
    # Create output directory
    OUTPUTS_DIR.mkdir(exist_ok=True)
    output_dir = OUTPUTS_DIR / model_name
    output_dir.mkdir(exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load data
    print("Loading data...")
    _, val_loader, test_loader = get_data_loaders()
    dataloader = test_loader if split == 'test' else val_loader
    
    # Load model - find the latest run directory
    print(f"Loading {model_name} model...")
    model = get_model(model_name, pretrained=False)
    
    # Find the most recent run directory for this model
    import glob
    run_dirs = sorted(glob.glob(str(MODELS_DIR / f"*_{model_name}_seed*")))
    if not run_dirs:
        raise FileNotFoundError(f"No trained model found for {model_name} in {MODELS_DIR}")
    
    latest_run = run_dirs[-1]  # Most recent run
    checkpoint_path = f"{latest_run}/{model_name}_best.pth"
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"Model trained for {checkpoint['epoch']} epochs")
    print(f"Validation accuracy during training: {checkpoint['val_acc']:.2f}%\n")
    
    # Evaluate
    print(f"Evaluating on {split} set...")
    preds, labels, probs = evaluate_model(model, dataloader, device)
    
    # Calculate metrics
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    
    # Overall accuracy
    accuracy = accuracy_score(labels, preds) * 100
    print(f"\nOverall Accuracy: {accuracy:.2f}%")
    
    # Top-5 accuracy
    top5_acc = calculate_top_k_accuracy(probs, labels, k=5)
    print(f"Top-5 Accuracy: {top5_acc:.2f}%")
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(labels, preds, average=None)
    
    print(f"\nMean Precision: {np.mean(precision):.4f}")
    print(f"Mean Recall: {np.mean(recall):.4f}")
    print(f"Mean F1-Score: {np.mean(f1):.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(labels, preds)
    
    # Save detailed classification report
    report = classification_report(labels, preds, 
                                   target_names=[f"Class_{i+1}" for i in range(NUM_CLASSES)],
                                   output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_path = output_dir / f"{split}_classification_report.csv"
    report_df.to_csv(report_path)
    print(f"\n Saved classification report to {report_path}")
    
    # Save per-class metrics
    metrics_df = pd.DataFrame({
        'Class': range(1, NUM_CLASSES + 1),
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Support': support
    })
    metrics_path = output_dir / f"{split}_per_class_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f" Saved per-class metrics to {metrics_path}")
    
    # Plot confusion matrix
    cm_path = output_dir / f"{split}_confusion_matrix.png"
    plot_confusion_matrix(cm, model_name, cm_path)
    
    # Plot per-class metrics
    metrics_plot_path = output_dir / f"{split}_per_class_metrics.png"
    plot_per_class_metrics(precision, recall, f1, model_name, metrics_plot_path)
    
    # Save summary
    summary = {
        'model_name': model_name,
        'split': split,
        'overall_accuracy': float(accuracy),
        'top5_accuracy': float(top5_acc),
        'mean_precision': float(np.mean(precision)),
        'mean_recall': float(np.mean(recall)),
        'mean_f1': float(np.mean(f1)),
    }
    
    import json
    summary_path = output_dir / f"{split}_evaluation_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f" Saved evaluation summary to {summary_path}")
    
    print("\n" + "="*70)
    print("Evaluation complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Ranjana Script model")
    parser.add_argument('--model', type=str, required=True,
                       choices=['custom_cnn', 'vgg16', 'resnet18', 'resnet34', 'resnet50', 
                               'efficientnet_b0', 'efficientnet_b1'],
                       help='Model to evaluate')
    parser.add_argument('--split', type=str, default='test',
                       choices=['val', 'test'],
                       help='Dataset split to evaluate on')
    
    args = parser.parse_args()
    
    comprehensive_evaluation(args.model, args.split)
