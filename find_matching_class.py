#!/usr/bin/env python3
"""
Find which training class most closely matches your handwritten image
This will tell us if it's a class numbering mismatch
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_image(image_path):
    """Preprocess with inversion"""
    img = Image.open(image_path)
    
    if img.mode != 'L':
        img = img.convert('L')
    
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    img_array = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(64, 64) / 255.0
    
    # Invert if needed
    if img_array.mean().item() > 0.5:
        img_array = 1.0 - img_array
    
    mean = 0.2677
    std = 0.4220
    img_tensor = (img_array - mean) / std
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    
    return img_tensor

def visual_similarity(img1_path, img2_path):
    """Calculate visual similarity between two images"""
    img1 = Image.open(img1_path).convert('L').resize((64, 64))
    img2 = Image.open(img2_path).convert('L').resize((64, 64))
    
    arr1 = np.array(img1).flatten()
    arr2 = np.array(img2).flatten()
    
    # Invert if needed
    if arr1.mean() > 127:
        arr1 = 255 - arr1
    if arr2.mean() > 127:
        arr2 = 255 - arr2
    
    # Calculate MSE (lower is more similar)
    mse = np.mean((arr1 - arr2) ** 2)
    return mse

def find_matching_class():
    """Find which class your handwritten image actually matches"""
    
    print("\n" + "="*80)
    print("🔍 FINDING WHICH CLASS YOUR HANDWRITTEN IMAGE MATCHES")
    print("="*80)
    
    your_image = "HandWritten/1.png"
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False, model_name='efficientnet_b0')
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"\n📄 Your image: {your_image}")
    print(f"🎯 Model prediction: Let's see...\n")
    
    # Get model prediction
    with torch.no_grad():
        img_tensor = preprocess_image(your_image).to(device)
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        predicted_class = torch.argmax(outputs, dim=1).item() + 1
        confidence = probabilities[0][predicted_class - 1].item() * 100
    
    print(f"🤖 Model says: Class {predicted_class} ({confidence:.2f}% confidence)")
    
    # Now check visual similarity with each class
    print(f"\n🔍 Checking visual similarity with all 36 classes...")
    print("="*80)
    
    data_dir = Path("data/Ranjana_36_classes/1 Training")
    similarities = []
    
    for class_num in range(1, 37):
        class_dir = data_dir / str(class_num)
        if not class_dir.exists():
            continue
        
        # Get first image from this class
        sample = list(class_dir.glob("*.png"))[0]
        
        # Calculate visual similarity
        mse = visual_similarity(your_image, sample)
        similarities.append((class_num, mse))
    
    # Sort by similarity (lower MSE = more similar)
    similarities.sort(key=lambda x: x[1])
    
    print("\n📊 Top 10 Most Visually Similar Classes:")
    print("-" * 80)
    for i, (cls, mse) in enumerate(similarities[:10], 1):
        marker = "👑" if i == 1 else f"{i}."
        model_match = " ← MODEL PREDICTED THIS!" if cls == predicted_class else ""
        print(f"   {marker} Class {cls:2d}: MSE = {mse:8.1f}{model_match}")
    
    best_match = similarities[0][0]
    print("\n" + "="*80)
    print(f"📌 VISUAL BEST MATCH: Class {best_match}")
    print(f"🤖 MODEL PREDICTION: Class {predicted_class}")
    
    if best_match == predicted_class:
        print(f"\n✅ Model prediction matches visual similarity!")
    else:
        print(f"\n❌ MISMATCH! Visual best match is Class {best_match}, but model predicts Class {predicted_class}")
        print(f"   This suggests your image might actually be Class {best_match} (not Class 1)")
    
    print("="*80 + "\n")

if __name__ == "__main__":
    find_matching_class()
