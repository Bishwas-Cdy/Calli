#!/usr/bin/env python3
"""
Test model on TEST dataset (not training!) for Class 3
This is the REAL test - unseen data that wasn't used for training
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import numpy as np
import random

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_exact(image_path):
    """EXACT training preprocessing"""
    img = Image.open(image_path)
    
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    img_array = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(64, 64) / 255.0
    
    mean, std = 0.2677, 0.4220
    img_tensor = (img_array - mean) / std
    return img_tensor.unsqueeze(0).unsqueeze(0)

def test_on_test_set():
    print("\n" + "="*70)
    print("TESTING MODEL ON TEST DATASET (UNSEEN DATA)")
    print("="*70 + "\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("✓ Model loaded\n")
    
    # Test on Class 3 from TEST set
    test_dir = Path("data/Ranjana_36_classes/3 Testing/3/")
    
    if not test_dir.exists():
        print(f"❌ Test directory not found: {test_dir}")
        return
    
    all_images = list(test_dir.glob("*.png"))
    
    if len(all_images) == 0:
        print(f"❌ No test images found in {test_dir}")
        return
    
    print(f"Found {len(all_images)} test images for Class 3")
    
    # Test on random 10 images
    test_images = random.sample(all_images, min(10, len(all_images)))
    
    correct = 0
    wrong = 0
    wrong_predictions = []
    
    print("\nTesting Class 3 from TEST dataset:")
    print("-" * 70)
    
    for img_path in test_images:
        img_tensor = preprocess_exact(img_path).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item() + 1
            confidence_pct = confidence.item() * 100
        
        if predicted_class == 3:
            correct += 1
            status = "✅"
        else:
            wrong += 1
            status = "❌"
            wrong_predictions.append((img_path.name, predicted_class, confidence_pct))
        
        print(f"{status} {img_path.name:20s} -> Predicted: Class {predicted_class:2d} ({confidence_pct:6.2f}%)")
    
    print("\n" + "="*70)
    print(f"TEST SET RESULTS: {correct} correct, {wrong} wrong out of {len(test_images)} images")
    print(f"Test Accuracy: {correct/len(test_images)*100:.1f}%")
    
    if wrong > 0:
        print("\n⚠️  MODEL IS MAKING ERRORS ON TEST SET!")
        print("Wrong predictions:")
        for name, pred, conf in wrong_predictions:
            print(f"  - {name} predicted as Class {pred} ({conf:.1f}%)")
    
    # Now compare test image statistics with your image
    print("\n" + "="*70)
    print("COMPARING PIXEL STATISTICS")
    print("="*70)
    
    # Get stats from test image
    test_img = Image.open(test_images[0])
    if test_img.mode == 'RGBA':
        bg = Image.new('RGB', test_img.size, (255, 255, 255))
        bg.paste(test_img, mask=test_img.split()[3])
        test_img = bg.convert('L')
    elif test_img.mode != 'L':
        test_img = test_img.convert('L')
    test_img = test_img.resize((64, 64), Image.Resampling.LANCZOS)
    test_pixels = np.array(test_img)
    
    # Get stats from your image
    your_img = Image.open("HandWritten/New 3.png")
    if your_img.mode == 'RGBA':
        bg = Image.new('RGB', your_img.size, (255, 255, 255))
        bg.paste(your_img, mask=your_img.split()[3])
        your_img = bg.convert('L')
    elif your_img.mode != 'L':
        your_img = your_img.convert('L')
    your_img = your_img.resize((64, 64), Image.Resampling.LANCZOS)
    your_pixels = np.array(your_img)
    
    print(f"\nTest Set Class 3 image (works correctly):")
    print(f"  Mean: {test_pixels.mean():.2f}")
    print(f"  Std:  {test_pixels.std():.2f}")
    
    print(f"\nYour Class 3 image (fails):")
    print(f"  Mean: {your_pixels.mean():.2f}")
    print(f"  Std:  {your_pixels.std():.2f}")
    
    print(f"\nDifference in mean: {abs(test_pixels.mean() - your_pixels.mean()):.2f}")
    
    print("="*70 + "\n")

if __name__ == "__main__":
    test_on_test_set()
