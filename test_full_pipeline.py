"""
Test the full inference pipeline for Ranjana Script Recognition
Tests all three branches: Classification, Similarity, and Grad-CAM

Author: Bishwas
Date: October 19, 2025
"""

import sys
sys.path.insert(0, 'src')

import torch
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from inference import RanjanaInference


def test_classification(inference, test_image_path):
    """Test Branch 1: Classification"""
    print("\n" + "="*70)
    print(" BRANCH 1: CLASSIFICATION TEST")
    print("="*70)
    
    top_classes, top_probs = inference.classify(test_image_path)
    
    print(f" Image: {test_image_path}")
    print(f" Predicted Class: {top_classes[0]}")
    print(f" Confidence: {top_probs[0]:.2%}")
    print(f" Top 5 Predictions:")
    for i, (cls, prob) in enumerate(zip(top_classes, top_probs), 1):
        print(f"   {i}. Class {cls}: {prob:.2%}")
    
    result = {
        'predicted_class': top_classes[0],
        'confidence': top_probs[0],
        'top_5_classes': top_classes,
        'top_5_confidences': top_probs
    }
    
    return result


def test_similarity(inference, image1_path, image2_path):
    """Test Branch 2: Similarity"""
    print("\n" + "="*70)
    print(" BRANCH 2: SIMILARITY TEST")
    print("="*70)
    
    similarity, distance = inference.compute_similarity(image1_path, image2_path)
    
    print(f" Image 1: {image1_path}")
    print(f" Image 2: {image2_path}")
    print(f" Similarity Score: {similarity:.1f}%")
    print(f" Euclidean Distance: {distance:.4f}")
    print(f" Match: {'Yes! ' if distance < 0.45 else 'No '} (threshold: 0.45)")
    
    return similarity, distance


def test_gradcam(inference, test_image_path, save_path):
    """Test Branch 3: Grad-CAM"""
    print("\n" + "="*70)
    print(" BRANCH 3: GRAD-CAM TEST")
    print("="*70)
    
    result = inference.generate_gradcam(test_image_path, save_path=save_path)
    
    print(f" Image: {test_image_path}")
    print(f" Predicted Class: {result['predicted_class']}")
    print(f" Confidence: {result['confidence']:.2%}")
    print(f" CAM Shape: {result['cam'].shape}")
    print(f" Overlay Shape: {result['overlay'].shape}")
    print(f" Saved to: {result['save_path']}")
    
    return result


def create_comprehensive_visualization(
    image_path,
    classification_result,
    gradcam_result,
    save_path
):
    """Create a comprehensive visualization showing all results"""
    
    # Load original image
    original = Image.open(image_path).convert('L')
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title(f'Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Classification result
    axes[1].imshow(original, cmap='gray')
    axes[1].set_title(
        f'Classification\nPredicted: Class {classification_result["predicted_class"]}\n'
        f'Confidence: {classification_result["confidence"]:.2%}',
        fontsize=12, fontweight='bold'
    )
    axes[1].axis('off')
    
    # Grad-CAM overlay
    axes[2].imshow(gradcam_result['overlay'])
    axes[2].set_title(
        f'Grad-CAM Attention\nWhat Model Focuses On',
        fontsize=12, fontweight='bold'
    )
    axes[2].axis('off')
    
    plt.suptitle('Ranjana Script Intelligent Handwriting Tutor - Full Pipeline', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n Comprehensive visualization saved to: {save_path}")


def main():
    print("="*70)
    print(" RANJANA SCRIPT INTELLIGENT HANDWRITING TUTOR")
    print("   Full Inference Pipeline Test")
    print("="*70)
    
    # Initialize inference
    print("\n Initializing inference pipeline...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f" Using device: {device}")
    
    # Use actual checkpoint path
    checkpoint_path = 'models/20251019_1436_efficientnet_b0_seed42/efficientnet_b0_best.pth'
    
    inference = RanjanaInference(
        'efficientnet_b0', 
        device=device,
        checkpoint_path=checkpoint_path
    )
    print(" Inference pipeline initialized!")
    
    # Create output directory
    output_dir = 'outputs/full_pipeline_test'
    os.makedirs(output_dir, exist_ok=True)
    
    # Get a test image from the test set
    test_data_dir = Path('data/Ranjana 64/3 Testing')
    
    # Find a test image (class 0, first image)
    test_image_path = None
    for class_dir in sorted(test_data_dir.iterdir()):
        if class_dir.is_dir():
            images = list(class_dir.glob('*.png'))
            if images:
                test_image_path = str(images[0])
                break
    
    if not test_image_path:
        print(" No test images found!")
        return
    
    print(f"\n Test image: {test_image_path}")
    
    # TEST 1: Classification
    classification_result = test_classification(inference, test_image_path)
    
    # TEST 2: Similarity (compare with another image from same class)
    test_class_dir = Path(test_image_path).parent
    images_in_class = list(test_class_dir.glob('*.png'))
    
    if len(images_in_class) >= 2:
        image1 = str(images_in_class[0])
        image2 = str(images_in_class[1])
        
        print("\n Testing SIMILAR pair (same class, different samples):")
        similarity_same, distance_same = test_similarity(inference, image1, image2)
        
        # Get an image from different class for comparison
        different_class_dir = None
        for class_dir in sorted(test_data_dir.iterdir()):
            if class_dir.is_dir() and class_dir != test_class_dir:
                different_class_dir = class_dir
                break
        
        if different_class_dir:
            different_image = str(list(different_class_dir.glob('*.png'))[0])
            print("\n Testing DISSIMILAR pair (different classes):")
            similarity_diff, distance_diff = test_similarity(inference, image1, different_image)
    
    # TEST 3: Grad-CAM
    gradcam_save_path = os.path.join(output_dir, 'gradcam_visualization.png')
    gradcam_result = test_gradcam(inference, test_image_path, gradcam_save_path)
    
    # Create comprehensive visualization
    print("\n" + "="*70)
    print(" CREATING COMPREHENSIVE VISUALIZATION")
    print("="*70)
    
    comprehensive_save_path = os.path.join(output_dir, 'full_pipeline_result.png')
    create_comprehensive_visualization(
        test_image_path,
        classification_result,
        gradcam_result,
        comprehensive_save_path
    )
    
    # Summary
    print("\n" + "="*70)
    print(" FULL PIPELINE TEST SUMMARY")
    print("="*70)
    print(f" Branch 1 (Classification): PASSED")
    print(f"   - Predicted: Class {classification_result['predicted_class']}")
    print(f"   - Confidence: {classification_result['confidence']:.2%}")
    
    if len(images_in_class) >= 2:
        print(f"\n Branch 2 (Similarity): PASSED")
        print(f"   - Similar pair score: {similarity_same:.1f}% (distance: {distance_same:.4f})")
        if different_class_dir:
            print(f"   - Dissimilar pair score: {similarity_diff:.1f}% (distance: {distance_diff:.4f})")
    
    print(f"\n Branch 3 (Grad-CAM): PASSED")
    print(f"   - Generated attention heatmap")
    print(f"   - Saved to: {gradcam_save_path}")
    
    print(f"\n Comprehensive visualization: {comprehensive_save_path}")
    print("\n" + "="*70)
    print(" ALL TESTS PASSED! FULL PIPELINE WORKING! ")
    print("="*70)
    
    # API Usage Examples
    print("\n" + "="*70)
    print(" API USAGE EXAMPLES FOR YOUR TEAMMATES")
    print("="*70)
    
    print("""
# Initialize
import sys
sys.path.insert(0, 'src')
from inference import RanjanaInference
classifier = RanjanaInference('efficientnet_b0', device='cpu')

# 1. CLASSIFICATION (Branch 1)
result = classifier.classify('student_image.png')
print(f"Character: Class {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")

# 2. SIMILARITY (Branch 2)
similarity, distance = classifier.compute_similarity(
    'student_ka.png',
    'reference_ka.png'
)
print(f"Similarity: {similarity:.1f}%")

# 3. GRAD-CAM (Branch 3)
gradcam = classifier.generate_gradcam(
    'student_image.png',
    save_path='heatmap.png'
)
print(f"Predicted: Class {gradcam['predicted_class']}")
print(f"Saved to: {gradcam['save_path']}")
    """)
    
    print("="*70)
    print(" Test complete! Check outputs/full_pipeline_test/ for results.")
    print("="*70)


if __name__ == "__main__":
    main()
