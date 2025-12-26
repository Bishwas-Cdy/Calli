#!/usr/bin/env python3
"""
Investigate the screenshot image that's predicting wrong
Compare with training Class 5 and Class 36
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_image(image_path):
    """Standard preprocessing"""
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
    
    return img_tensor.unsqueeze(0).unsqueeze(0), img

def investigate():
    print("\n" + "="*70)
    print("INVESTIGATING SCREENSHOT IMAGE")
    print("="*70 + "\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    
    checkpoint = torch.load('models/New_model/efficientnet_b0_augmented_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print("✓ Model loaded\n")
    
    # Test the screenshot
    screenshot_path = Path("Test/Screenshot_27-Oct_16-19-35_30348.png")
    
    print(f"Testing: {screenshot_path.name}")
    print(f"You say it should be: Class 5")
    print("="*70)
    
    img_tensor, processed_img = preprocess_image(screenshot_path)
    img_tensor = img_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # Get prediction
        confidence, predicted = torch.max(probabilities, 1)
        predicted_class = predicted.item() + 1
        confidence_pct = confidence.item() * 100
    
    print(f"\n🎯 Model predicted: CLASS {predicted_class} ({confidence_pct:.2f}%)")
    print(f"❌ WRONG! Should be CLASS 5\n")
    
    # Show top 10 predictions
    top10_prob, top10_idx = torch.topk(probabilities[0], 10)
    print("Top 10 predictions:")
    for i, (prob, idx) in enumerate(zip(top10_prob, top10_idx), 1):
        class_num = idx.item() + 1
        prob_pct = prob.item() * 100
        marker = "👑" if i == 1 else f"{i:2d}."
        expected = " ← EXPECTED!" if class_num == 5 else ""
        print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%{expected}")
    
    # Check where Class 5 ranked
    class5_prob = probabilities[0][4].item() * 100  # Class 5 is index 4
    class36_prob = probabilities[0][35].item() * 100  # Class 36 is index 35
    
    print(f"\n📊 Class 5 probability: {class5_prob:.4f}%")
    print(f"📊 Class 36 probability: {class36_prob:.4f}%")
    print(f"📊 Difference: {abs(class36_prob - class5_prob):.4f}%")
    
    # Compare with training images
    print("\n" + "="*70)
    print("COMPARING WITH TRAINING DATA")
    print("="*70)
    
    # Test training Class 5
    train_class5 = Path("data/Ranjana_36_classes/1 Training/5/5 (1).png")
    if train_class5.exists():
        print("\nTesting Training Class 5 image:")
        img_tensor5, _ = preprocess_image(train_class5)
        img_tensor5 = img_tensor5.to(device)
        
        with torch.no_grad():
            outputs5 = model(img_tensor5)
            probs5 = torch.nn.functional.softmax(outputs5, dim=1)
            conf5, pred5 = torch.max(probs5, 1)
            pred_class5 = pred5.item() + 1
            conf_pct5 = conf5.item() * 100
        
        print(f"  Predicted: Class {pred_class5} ({conf_pct5:.2f}%)")
    
    # Test training Class 36
    train_class36 = Path("data/Ranjana_36_classes/1 Training/36/36 (1).png")
    if train_class36.exists():
        print("\nTesting Training Class 36 image:")
        img_tensor36, _ = preprocess_image(train_class36)
        img_tensor36 = img_tensor36.to(device)
        
        with torch.no_grad():
            outputs36 = model(img_tensor36)
            probs36 = torch.nn.functional.softmax(outputs36, dim=1)
            conf36, pred36 = torch.max(probs36, 1)
            pred_class36 = pred36.item() + 1
            conf_pct36 = conf36.item() * 100
        
        print(f"  Predicted: Class {pred_class36} ({conf_pct36:.2f}%)")
    
    # Save comparison
    print("\n" + "="*70)
    print("SAVING VISUAL COMPARISON")
    print("="*70)
    
    processed_img.save('Test/DEBUG_screenshot_processed.png')
    print("✓ Saved: Test/DEBUG_screenshot_processed.png")
    
    print("\n" + "="*70)
    print("CONCLUSION:")
    print("="*70)
    print("The model is confusing Class 5 with Class 36.")
    print("This means:")
    print("1. Class 5 and 36 might look very similar")
    print("2. Your screenshot might be ambiguous")
    print("3. OR the model needs more training on these specific classes")
    print("="*70 + "\n")

if __name__ == "__main__":
    investigate()
