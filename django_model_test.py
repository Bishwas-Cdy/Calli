#!/usr/bin/env python3
"""
Standalone model test - Simulates Django backend usage
This script works WITHOUT the src folder - just the model file!
"""

import torch
import torch.nn as nn
from torchvision import models
from PIL import Image
import numpy as np

# ============================================================================
# MODEL DEFINITION (copy this to your Django backend)
# ============================================================================

class EfficientNetModel(nn.Module):
    """EfficientNet-B0 for Ranjana script recognition"""
    def __init__(self, num_classes=36, pretrained=True):
        super(EfficientNetModel, self).__init__()
        
        # Load EfficientNet-B0
        if pretrained:
            self.efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        else:
            self.efficientnet = models.efficientnet_b0(weights=None)
        
        # Modify first conv layer for grayscale (1 channel instead of 3)
        self.efficientnet.features[0][0] = nn.Conv2d(
            1, 32, kernel_size=3, stride=2, padding=1, bias=False
        )
        
        # Modify classifier for num_classes
        in_features = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier[1] = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        return self.efficientnet(x)


# ============================================================================
# PREPROCESSING (copy this to your Django backend)
# ============================================================================

def preprocess_image(image_path, mean=0.2677, std=0.4220):
    """
    Preprocess image for model inference
    
    Args:
        image_path: Path to image file
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        torch.Tensor: Preprocessed image tensor (1, 1, 64, 64)
    """
    # Load image
    img = Image.open(image_path)
    
    # Handle RGBA (convert to grayscale with white background)
    if img.mode == 'RGBA':
        background = Image.new('RGB', img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Convert to numpy array and normalize to [0, 1]
    img_array = np.array(img, dtype=np.float32) / 255.0
    
    # Normalize with dataset statistics
    img_array = (img_array - mean) / std
    
    # Convert to tensor: (1, 1, 64, 64)
    img_tensor = torch.from_numpy(img_array).float()
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    
    return img_tensor


# ============================================================================
# MODEL LOADING (copy this to your Django backend)
# ============================================================================

def load_model(model_path, device='cuda'):
    """
    Load trained model
    
    Args:
        model_path: Path to .pth model file
        device: 'cuda' or 'cpu'
    
    Returns:
        model: Loaded model in eval mode
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = EfficientNetModel(num_classes=36, pretrained=False)
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Move to device and set to eval mode
    model = model.to(device)
    model.eval()
    
    return model, device


# ============================================================================
# INFERENCE (copy this to your Django backend)
# ============================================================================

def predict(model, image_tensor, device):
    """
    Predict class for preprocessed image
    
    Args:
        model: Loaded model
        image_tensor: Preprocessed image tensor
        device: torch device
    
    Returns:
        predicted_class: Predicted class (1-36)
        confidence: Confidence percentage
        top5_classes: List of top 5 (class, probability) tuples
    """
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # Get top prediction
        confidence, predicted = torch.max(probabilities, 1)
        predicted_class = predicted.item() + 1  # Convert to 1-indexed
        confidence_pct = confidence.item() * 100
        
        # Get top 5 predictions
        top5_prob, top5_idx = torch.topk(probabilities[0], 5)
        top5_classes = [
            (idx.item() + 1, prob.item() * 100)
            for idx, prob in zip(top5_idx, top5_prob)
        ]
    
    return predicted_class, confidence_pct, top5_classes


# ============================================================================
# TEST FUNCTION
# ============================================================================

def test_standalone():
    """Test the model standalone (like Django would use it)"""
    print("\n" + "="*70)
    print("STANDALONE MODEL TEST (Django Simulation)")
    print("="*70 + "\n")
    
    # Load model
    model_path = 'models/New_model/efficientnet_b0_augmented_best.pth'
    print(f"Loading model from: {model_path}")
    model, device = load_model(model_path)
    print(f"✓ Model loaded on {device}\n")
    
    # Test images
    test_images = [
        ('HandWritten/1.png', 1),
        ('HandWritten/2.png', 2),
        ('HandWritten/New 3.png', 3),
        ('User_Pic/1.jpeg', 1),
        ('User_Pic/3.jpeg', 3),
    ]
    
    for img_path, expected_class in test_images:
        try:
            print(f"Testing: {img_path}")
            print(f"Expected: Class {expected_class}")
            
            # Preprocess
            img_tensor = preprocess_image(img_path)
            
            # Predict
            pred_class, confidence, top5 = predict(model, img_tensor, device)
            
            # Show result
            correct = "✅" if pred_class == expected_class else "❌"
            print(f"{correct} Predicted: Class {pred_class} ({confidence:.2f}%)")
            print(f"Top 5: {top5[:3]}")
            print()
            
        except Exception as e:
            print(f"❌ Error: {e}\n")
    
    print("="*70)
    print("✓ Standalone test complete!")
    print("This is exactly how Django will use the model.")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_standalone()
