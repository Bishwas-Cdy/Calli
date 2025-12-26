"""
Grad-CAM Visualization Script
Generate heatmap visualizations for Ranjana character classification model.

This script:
1. Loads the trained classification model
2. Samples test images (correct/incorrect predictions)
3. Generates Grad-CAM heatmaps
4. Saves visualizations for analysis

Author: Bishwas
Date: October 19, 2025
Branch 3: Explainability & Visualization
"""

import torch
import torch.nn.functional as F
import numpy as np
import argparse
import os
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

from gradcam import GradCAM, visualize_prediction
from models import get_model
from data_loader import get_data_loaders, get_transforms
from config import config


def load_model(checkpoint_path: str, model_name: str, num_classes: int, device: str):
    """Load trained classification model."""
    model = get_model(model_name, num_classes, pretrained=False)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    val_acc = checkpoint.get('val_accuracy', None)
    print(f" Loaded model from: {checkpoint_path}")
    print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
    if val_acc is not None:
        print(f"   Val Accuracy: {val_acc:.2%}")
    
    return model


def get_sample_images(data_loader, model, device, num_correct=5, num_incorrect=5):
    """
    Get sample images for visualization.
    
    Returns:
        correct_samples: List of (image_path, true_label, pred_label, confidence)
        incorrect_samples: List of (image_path, true_label, pred_label, confidence)
    """
    model.eval()
    correct_samples = []
    incorrect_samples = []
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Finding samples"):
            outputs = model(images.to(device))
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            for i in range(len(images)):
                pred = preds[i].item()
                label = labels[i].item()
                conf = probs[i, pred].item()
                
                # Get image path (if available in dataset)
                # For now, we'll store the image tensor directly
                sample = {
                    'image': images[i],
                    'true_label': label,
                    'pred_label': pred,
                    'confidence': conf
                }
                
                if pred == label and len(correct_samples) < num_correct:
                    correct_samples.append(sample)
                elif pred != label and len(incorrect_samples) < num_incorrect:
                    incorrect_samples.append(sample)
                
                if len(correct_samples) >= num_correct and len(incorrect_samples) >= num_incorrect:
                    return correct_samples, incorrect_samples
    
    return correct_samples, incorrect_samples


def visualize_samples(
    model,
    samples,
    sample_type,
    save_dir,
    device,
    gradcam
):
    """
    Generate Grad-CAM visualizations for samples.
    
    Args:
        model: Classification model
        samples: List of sample dictionaries
        sample_type: 'correct' or 'incorrect'
        save_dir: Directory to save visualizations
        device: Device to run on
        gradcam: GradCAM instance
    """
    os.makedirs(save_dir, exist_ok=True)
    
    for idx, sample in enumerate(samples):
        image_tensor = sample['image'].unsqueeze(0).to(device)
        true_label = sample['true_label']
        pred_label = sample['pred_label']
        confidence = sample['confidence']
        
        # Generate Grad-CAM
        cam, overlay = gradcam(image_tensor)
        
        # Create figure with original, heatmap, and overlay
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        # Original image
        original = image_tensor.squeeze().cpu().numpy()
        axes[0].imshow(original, cmap='gray')
        axes[0].set_title(f'Original\nTrue: {true_label}, Pred: {pred_label}')
        axes[0].axis('off')
        
        # CAM heatmap
        axes[1].imshow(cam, cmap='jet')
        axes[1].set_title(f'Activation Map\nConf: {confidence:.2%}')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        # Save
        filename = f'{sample_type}_{idx+1}_true{true_label}_pred{pred_label}_conf{confidence:.2f}.png'
        save_path = os.path.join(save_dir, filename)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   Saved: {filename}")


def create_comparison_grid(
    model,
    samples,
    save_path,
    device,
    gradcam,
    title="Grad-CAM Visualizations"
):
    """
    Create a grid comparing multiple samples.
    """
    num_samples = len(samples)
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx, sample in enumerate(samples):
        image_tensor = sample['image'].unsqueeze(0).to(device)
        true_label = sample['true_label']
        pred_label = sample['pred_label']
        confidence = sample['confidence']
        
        # Generate Grad-CAM
        cam, overlay = gradcam(image_tensor)
        
        # Original
        original = image_tensor.squeeze().cpu().numpy()
        axes[idx, 0].imshow(original, cmap='gray')
        axes[idx, 0].set_title(f'True: {true_label}, Pred: {pred_label}')
        axes[idx, 0].axis('off')
        
        # CAM
        axes[idx, 1].imshow(cam, cmap='jet')
        axes[idx, 1].set_title(f'Confidence: {confidence:.2%}')
        axes[idx, 1].axis('off')
        
        # Overlay
        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title('Focus Regions')
        axes[idx, 2].axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f" Saved comparison grid: {save_path}")


def analyze_class_activations(
    model,
    data_loader,
    target_classes,
    save_dir,
    device,
    gradcam,
    num_samples_per_class=3
):
    """
    Analyze Grad-CAM activations for specific classes.
    Useful for understanding what the model looks for in each character.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    class_samples = {cls: [] for cls in target_classes}
    
    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Collecting class samples"):
            for i in range(len(images)):
                label = labels[i].item()
                
                if label in target_classes and len(class_samples[label]) < num_samples_per_class:
                    # Predict
                    image_tensor = images[i].unsqueeze(0).to(device)
                    output = model(image_tensor)
                    pred = output.argmax(dim=1).item()
                    conf = F.softmax(output, dim=1)[0, pred].item()
                    
                    # Only include correct predictions
                    if pred == label:
                        class_samples[label].append({
                            'image': images[i],
                            'true_label': label,
                            'pred_label': pred,
                            'confidence': conf
                        })
            
            # Check if we have enough samples
            if all(len(samples) >= num_samples_per_class for samples in class_samples.values()):
                break
    
    # Generate visualizations for each class
    for cls, samples in class_samples.items():
        if samples:
            save_path = os.path.join(save_dir, f'class_{cls}_activations.png')
            create_comparison_grid(
                model, samples, save_path, device, gradcam,
                title=f'Class {cls} - What the Model Focuses On'
            )


def main():
    parser = argparse.ArgumentParser(description='Generate Grad-CAM visualizations')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--model', type=str, default='efficientnet_b0',
                        help='Model architecture')
    parser.add_argument('--output_dir', type=str, default='outputs/gradcam',
                        help='Output directory for visualizations')
    parser.add_argument('--num_correct', type=int, default=5,
                        help='Number of correct predictions to visualize')
    parser.add_argument('--num_incorrect', type=int, default=5,
                        help='Number of incorrect predictions to visualize')
    parser.add_argument('--target_classes', type=int, nargs='+', default=None,
                        help='Specific classes to analyze (e.g., 1 5 10)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    num_classes = config['dataset']['num_classes']
    model = load_model(args.checkpoint, args.model, num_classes, device)
    
    # Initialize Grad-CAM
    gradcam = GradCAM(model)
    print(" Grad-CAM initialized")
    
    # Load test data
    _, _, test_loader = get_data_loaders(
        batch_size=32,
        num_workers=4
    )
    print(f" Loaded test data")
    
    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Get sample images
    print(f"\n Finding sample images...")
    correct_samples, incorrect_samples = get_sample_images(
        test_loader, model, device,
        num_correct=args.num_correct,
        num_incorrect=args.num_incorrect
    )
    
    print(f"   Found {len(correct_samples)} correct predictions")
    print(f"   Found {len(incorrect_samples)} incorrect predictions")
    
    # Generate visualizations
    print(f"\n Generating visualizations...")
    
    # Correct predictions
    if correct_samples:
        print("\n Correct Predictions:")
        visualize_samples(
            model, correct_samples, 'correct',
            os.path.join(output_dir, 'correct'),
            device, gradcam
        )
        
        # Create grid
        create_comparison_grid(
            model, correct_samples[:min(5, len(correct_samples))],
            os.path.join(output_dir, 'correct_predictions_grid.png'),
            device, gradcam,
            title="Correct Predictions - Model Focus Analysis"
        )
    
    # Incorrect predictions
    if incorrect_samples:
        print("\n Incorrect Predictions:")
        visualize_samples(
            model, incorrect_samples, 'incorrect',
            os.path.join(output_dir, 'incorrect'),
            device, gradcam
        )
        
        # Create grid
        create_comparison_grid(
            model, incorrect_samples[:min(5, len(incorrect_samples))],
            os.path.join(output_dir, 'incorrect_predictions_grid.png'),
            device, gradcam,
            title="Incorrect Predictions - Mistake Analysis"
        )
    
    # Analyze specific classes if requested
    if args.target_classes:
        print(f"\n Analyzing specific classes: {args.target_classes}")
        analyze_class_activations(
            model, test_loader, args.target_classes,
            os.path.join(output_dir, 'class_analysis'),
            device, gradcam
        )
    
    # Save summary
    summary = {
        'checkpoint': args.checkpoint,
        'model': args.model,
        'num_correct_samples': len(correct_samples),
        'num_incorrect_samples': len(incorrect_samples),
        'output_directory': output_dir
    }
    
    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n Done! Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
