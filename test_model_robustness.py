#!/usr/bin/env python3
"""
Test if the model can correctly identify multiple Class 3 images from training set
"""

import torch
import sys
from pathlib import Path
from PIL import Image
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

def test_training_class3():
    print("\n" + "="*70)
    print("TESTING MODEL ON 10 RANDOM CLASS 3 TRAINING IMAGES")
    print("="*70 + "\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("✓ Model loaded\n")
    
    # Get all Class 3 training images
    train_dir = Path("data/Ranjana_36_classes/1 Training/3/")
    all_images = list(train_dir.glob("*.png"))
    
    if len(all_images) < 10:
        print(f"⚠️  Only found {len(all_images)} images")
        test_images = all_images
    else:
        test_images = random.sample(all_images, 10)
    
    correct = 0
    wrong = 0
    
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
        
        print(f"{status} {img_path.name:20s} -> Predicted: Class {predicted_class:2d} ({confidence_pct:6.2f}%)")
    
    print("\n" + "="*70)
    print(f"RESULTS: {correct} correct, {wrong} wrong out of {len(test_images)} images")
    print(f"Accuracy: {correct/len(test_images)*100:.1f}%")
    
    if wrong > 0:
        print("\n⚠️  MODEL IS MAKING ERRORS ON TRAINING DATA!")
        print("This confirms the model has a problem, not the dataset.")
    else:
        print("\n✅ Model is 100% correct on training data.")
        print("The issue might be with image preprocessing or handwriting style.")
    
    print("="*70 + "\n")

if __name__ == "__main__":
    test_training_class3()
