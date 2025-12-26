#!/usr/bin/env python3
"""
Quick test script for the NEW 36-class model
Tests on your professional images from User_Pic
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_image(image_path):
    """
    Apply the SAME preprocessing as training:
    - Convert to grayscale
    - Resize to 64x64
    - Contrast adjustment if needed
    - Normalize with dataset stats
    """
    img = Image.open(image_path)
    
    # Convert to grayscale
    if img.mode != 'L':
        img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Convert to tensor [0-1]
    img_array = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(64, 64) / 255.0
    
    # Contrast adjustment (same as training)
    mean_intensity = img_array.mean().item()
    if mean_intensity > 0.5:
        img_array = img_array * 0.6
    
    # Normalize with dataset stats (from 36-class dataset)
    mean = 0.2677
    std = 0.4220
    img_tensor = (img_array - mean) / std
    
    # Add channel and batch dimensions: [1, 1, 64, 64]
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    
    return img_tensor

def test_model(model_path, image_paths):
    """Test model on given images"""
    
    print("\n" + "="*80)
    print("TESTING NEW 36-CLASS MODEL")
    print("="*80)
    print(f"\n📂 Model: {model_path}")
    print(f"📊 Classes: 1-36 (36 classes total)")
    print(f"🖼️  Images to test: {len(image_paths)}")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    
    model = EfficientNetModel(num_classes=36, pretrained=False, model_name='efficientnet_b0')
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    
    with torch.no_grad():
        for i, img_path in enumerate(image_paths, 1):
            print(f"\n{'='*80}")
            print(f"Image {i}/{len(image_paths)}: {img_path}")
            print(f"{'='*80}")
            
            # Preprocess
            img_tensor = preprocess_image(img_path).to(device)
            
            # Predict
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Get top 5 predictions
            top5_prob, top5_idx = torch.topk(probabilities, k=min(5, 36))
            
            # Adjust class IDs (model outputs 0-35, real classes are 1-36)
            top5_classes = top5_idx[0].cpu().numpy() + 1
            top5_probs = top5_prob[0].cpu().numpy() * 100
            
            predicted_class = top5_classes[0]
            confidence = top5_probs[0]
            
            # Get expected class from filename
            expected_class = None
            filename = Path(img_path).stem
            if '1' in filename and filename.split('.')[0] == '1':
                expected_class = 1
            elif '3' in filename and filename.split('.')[0] == '3':
                expected_class = 3
            elif '13' in filename:
                expected_class = 13
            
            # Display result
            if expected_class:
                is_correct = predicted_class == expected_class
                status = "✅ CORRECT!" if is_correct else "❌ WRONG!"
                print(f"\n📌 Expected Class: {expected_class}")
                print(f"🎯 Predicted Class: {predicted_class} ({confidence:.2f}% confidence)")
                print(f"📊 Result: {status}")
            else:
                print(f"\n🎯 Predicted Class: {predicted_class} ({confidence:.2f}% confidence)")
            
            print(f"\n📊 Top 5 Predictions:")
            for j, (cls, prob) in enumerate(zip(top5_classes, top5_probs), 1):
                marker = "👑" if j == 1 else f"{j}."
                correct_marker = " ← Expected!" if cls == expected_class else ""
                print(f"   {marker} Class {cls:2d}: {prob:6.2f}%{correct_marker}")
    
    print("\n" + "="*80)
    print("✅ TESTING COMPLETE!")
    print("="*80 + "\n")

if __name__ == "__main__":
    # Test images
    test_images = [
        "User_Pic/1.jpeg",
        "User_Pic/3.jpeg", 
        "User_Pic/13.png"
    ]
    
    # Model path
    model_path = "models/New_model/efficientnet_b0_best.pth"
    
    # Run test
    test_model(model_path, test_images)
