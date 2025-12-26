#!/usr/bin/env python3
"""
Compare your Class 3 image with training Class 3 and Class 9
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import numpy as np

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

def test_images():
    print("\n" + "="*70)
    print("COMPARING: YOUR 'CLASS 3' vs TRAINING CLASS 3 vs TRAINING CLASS 9")
    print("="*70 + "\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("✓ Model loaded\n")
    
    # Test your Class 3 image
    your_img = Path("HandWritten/New 3.png")
    if your_img.exists():
        img_tensor = preprocess_exact(your_img).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            top5_prob, top5_idx = torch.topk(probabilities[0], 5)
        
        print("📸 YOUR IMAGE (labeled as Class 3 in YouTube):")
        print("-" * 70)
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%")
        print()
    
    # Test training Class 3
    train_class3 = Path("data/Ranjana_36_classes/1 Training/3/3 (1).png")
    if train_class3.exists():
        img_tensor = preprocess_exact(train_class3).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            top5_prob, top5_idx = torch.topk(probabilities[0], 5)
        
        print("📚 TRAINING CLASS 3 IMAGE:")
        print("-" * 70)
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%")
        print()
    
    # Test training Class 9
    train_class9 = Path("data/Ranjana_36_classes/1 Training/9/9 (1).png")
    if train_class9.exists():
        img_tensor = preprocess_exact(train_class9).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            top5_prob, top5_idx = torch.topk(probabilities[0], 5)
        
        print("📚 TRAINING CLASS 9 IMAGE:")
        print("-" * 70)
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%")
        print()
    
    # Save comparison images
    print("💾 SAVING VISUAL COMPARISON:")
    print("-" * 70)
    
    # Your image
    img = Image.open(your_img)
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    img.save('HandWritten/COMPARE_your_class3.png')
    print("✓ Saved: HandWritten/COMPARE_your_class3.png")
    
    # Training Class 3
    if train_class3.exists():
        img3 = Image.open(train_class3)
        if img3.mode == 'RGBA':
            bg = Image.new('RGB', img3.size, (255, 255, 255))
            bg.paste(img3, mask=img3.split()[3])
            img3 = bg.convert('L')
        elif img3.mode != 'L':
            img3 = img3.convert('L')
        img3 = img3.resize((64, 64), Image.Resampling.LANCZOS)
        img3.save('HandWritten/COMPARE_train_class3.png')
        print("✓ Saved: HandWritten/COMPARE_train_class3.png")
    
    # Training Class 9
    if train_class9.exists():
        img9 = Image.open(train_class9)
        if img9.mode == 'RGBA':
            bg = Image.new('RGB', img9.size, (255, 255, 255))
            bg.paste(img9, mask=img9.split()[3])
            img9 = bg.convert('L')
        elif img9.mode != 'L':
            img9 = img9.convert('L')
        img9 = img9.resize((64, 64), Image.Resampling.LANCZOS)
        img9.save('HandWritten/COMPARE_train_class9.png')
        print("✓ Saved: HandWritten/COMPARE_train_class9.png")
    
    print("\n🔍 CONCLUSION:")
    print("-" * 70)
    print("Compare the saved images to see if your 'Class 3' actually")
    print("looks more like Class 9 from the training data!")
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    test_images()
