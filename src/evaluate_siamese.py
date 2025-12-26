"""
Evaluation script for Siamese Network
Test set evaluation with ROC curve and distance analysis
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix
import torch
from pathlib import Path
from tqdm import tqdm
import json

from config import config, MODELS_DIR, OUTPUTS_DIR
from siamese_network import SiameseNetwork, ContrastiveLoss
from siamese_dataset import get_siamese_data_loaders


def evaluate_siamese(checkpoint_path, split='test'):
    """
    Comprehensive evaluation of Siamese Network
    
    Args:
        checkpoint_path: Path to checkpoint file
        split: 'val' or 'test'
    """
    checkpoint_path = Path(checkpoint_path)
    
    print("="*70)
    print(f"Siamese Network Evaluation - {split.upper()} SET")
    print("="*70 + "\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    backbone = checkpoint['backbone']
    embedding_dim = checkpoint['embedding_dim']
    margin = checkpoint['margin']
    
    print(f"  Backbone: {backbone}")
    print(f"  Embedding dim: {embedding_dim}")
    print(f"  Training epochs: {checkpoint['epoch']}")
    print(f"  Best val acc: {checkpoint['val_acc']:.2f}%\n")
    
    # Load data
    print("Loading data...")
    _, val_loader, test_loader = get_siamese_data_loaders(
        root_dir=config['paths']['data_dir'],
        batch_size=config['training']['batch_size'],
        pairs_per_class=config.get('siamese', {}).get('pairs_per_class', 100),
        num_workers=config['hardware']['num_workers']
    )
    
    dataloader = test_loader if split == 'test' else val_loader
    
    # Load model
    print(f"Loading Siamese Network...")
    model = SiameseNetwork(
        backbone=backbone,
        embedding_dim=embedding_dim,
        pretrained_path=None
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(" Model loaded\n")
    
    # Evaluate
    print(f"Evaluating on {split} set...")
    all_distances = []
    all_labels = []
    all_predictions = []
    
    criterion = ContrastiveLoss(margin=margin)
    running_loss = 0.0
    
    with torch.no_grad():
        for img1, img2, labels in tqdm(dataloader, desc="Processing"):
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            # Get embeddings
            emb1, emb2 = model(img1, img2)
            
            # Calculate loss
            loss = criterion(emb1, emb2, labels)
            running_loss += loss.item() * img1.size(0)
            
            # Calculate distances
            distances = torch.nn.functional.pairwise_distance(emb1, emb2)
            
            all_distances.extend(distances.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_distances = np.array(all_distances)
    all_labels = np.array(all_labels)
    
    avg_loss = running_loss / len(all_labels)
    
    # Setup output directory
    run_name = checkpoint_path.parent.name
    output_dir = OUTPUTS_DIR / f"siamese_{split}" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("EVALUATION RESULTS")
    print('='*70 + '\n')
    
    print(f"Average Loss: {avg_loss:.4f}\n")
    
    # Test different thresholds and find optimal
    thresholds = np.arange(0.1, 2.0, 0.05)
    accuracies = []
    
    for threshold in thresholds:
        predictions = (all_distances >= threshold).astype(float)
        accuracy = (predictions == all_labels).mean() * 100
        accuracies.append(accuracy)
    
    optimal_idx = np.argmax(accuracies)
    optimal_threshold = thresholds[optimal_idx]
    optimal_accuracy = accuracies[optimal_idx]
    
    print(f"Optimal Threshold: {optimal_threshold:.3f}")
    print(f"Accuracy at Optimal Threshold: {optimal_accuracy:.2f}%\n")
    
    # Get predictions at optimal threshold
    all_predictions = (all_distances >= optimal_threshold).astype(float)
    
    # ROC Curve
    fpr, tpr, roc_thresholds = roc_curve(all_labels, all_distances)
    roc_auc = auc(fpr, tpr)
    
    print(f"ROC AUC Score: {roc_auc:.4f}\n")
    
    # Precision-Recall Curve
    precision, recall, pr_thresholds = precision_recall_curve(all_labels, all_distances)
    
    # Distance statistics
    similar_distances = all_distances[all_labels == 0]  # Same class
    dissimilar_distances = all_distances[all_labels == 1]  # Different class
    
    print("Distance Statistics:")
    print(f"  Similar pairs (same class):")
    print(f"    Mean: {similar_distances.mean():.4f}")
    print(f"    Std: {similar_distances.std():.4f}")
    print(f"    Min: {similar_distances.min():.4f}, Max: {similar_distances.max():.4f}")
    print(f"  Dissimilar pairs (different class):")
    print(f"    Mean: {dissimilar_distances.mean():.4f}")
    print(f"    Std: {dissimilar_distances.std():.4f}")
    print(f"    Min: {dissimilar_distances.min():.4f}, Max: {dissimilar_distances.max():.4f}\n")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    print("Confusion Matrix:")
    print(f"                 Predicted Similar  Predicted Dissimilar")
    print(f"Actual Similar        {cm[0,0]:<10}      {cm[0,1]:<10}")
    print(f"Actual Dissimilar     {cm[1,0]:<10}      {cm[1,1]:<10}\n")
    
    # Calculate metrics
    tn, fp, fn, tp = cm.ravel()
    precision_similar = tn / (tn + fn) if (tn + fn) > 0 else 0
    recall_similar = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision_dissimilar = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_dissimilar = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"Precision (Similar): {precision_similar:.4f}")
    print(f"Recall (Similar): {recall_similar:.4f}")
    print(f"Precision (Dissimilar): {precision_dissimilar:.4f}")
    print(f"Recall (Dissimilar): {recall_dissimilar:.4f}\n")
    
    # Save summary
    summary = {
        'split': split,
        'checkpoint': str(checkpoint_path),
        'avg_loss': float(avg_loss),
        'optimal_threshold': float(optimal_threshold),
        'optimal_accuracy': float(optimal_accuracy),
        'roc_auc': float(roc_auc),
        'similar_mean_distance': float(similar_distances.mean()),
        'similar_std_distance': float(similar_distances.std()),
        'dissimilar_mean_distance': float(dissimilar_distances.mean()),
        'dissimilar_std_distance': float(dissimilar_distances.std()),
        'precision_similar': float(precision_similar),
        'recall_similar': float(recall_similar),
        'precision_dissimilar': float(precision_dissimilar),
        'recall_dissimilar': float(recall_dissimilar)
    }
    
    summary_path = output_dir / f"{split}_evaluation_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f" Saved summary to {summary_path}")
    
    # Plot 1: ROC Curve
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - Siamese Network ({split.upper()} set)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    roc_path = output_dir / f"{split}_roc_curve.png"
    plt.savefig(roc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Saved ROC curve to {roc_path}")
    
    # Plot 2: Distance Distribution
    plt.figure(figsize=(12, 6))
    plt.hist(similar_distances, bins=50, alpha=0.6, label='Similar (same class)', color='green', edgecolor='black')
    plt.hist(dissimilar_distances, bins=50, alpha=0.6, label='Dissimilar (diff class)', color='red', edgecolor='black')
    plt.axvline(optimal_threshold, color='blue', linestyle='--', linewidth=2, label=f'Optimal threshold ({optimal_threshold:.3f})')
    plt.xlabel('Euclidean Distance', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'Distance Distribution - Siamese Network ({split.upper()} set)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    dist_path = output_dir / f"{split}_distance_distribution.png"
    plt.savefig(dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Saved distance distribution to {dist_path}")
    
    # Plot 3: Threshold vs Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, accuracies, linewidth=2, color='darkblue')
    plt.axvline(optimal_threshold, color='red', linestyle='--', linewidth=2, label=f'Optimal: {optimal_threshold:.3f}')
    plt.axhline(optimal_accuracy, color='red', linestyle='--', linewidth=1, alpha=0.5)
    plt.xlabel('Distance Threshold', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(f'Threshold vs Accuracy - Siamese Network ({split.upper()} set)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    thresh_path = output_dir / f"{split}_threshold_accuracy.png"
    plt.savefig(thresh_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Saved threshold analysis to {thresh_path}")
    
    # Plot 4: Precision-Recall Curve
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='purple', lw=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve - Siamese Network ({split.upper()} set)', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    pr_path = output_dir / f"{split}_precision_recall_curve.png"
    plt.savefig(pr_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Saved precision-recall curve to {pr_path}")
    
    print(f"\n{'='*70}")
    print("Evaluation complete!")
    print('='*70 + '\n')
    
    return summary


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Siamese Network")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file')
    parser.add_argument('--split', type=str, default='test',
                       choices=['val', 'test'],
                       help='Dataset split to evaluate on')
    
    args = parser.parse_args()
    
    evaluate_siamese(args.checkpoint, args.split)
