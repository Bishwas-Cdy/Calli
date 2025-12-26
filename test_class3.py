#!/usr/bin/env python3
"""
Test Class 3 handwritten image
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_exact(image_path):
    """Exact preprocessing matching training"""
    img = Image.open(image_path)
    
    # Handle RGBA - paste on white background like training
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Convert to tensor
    img_array = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(64, 64) / 255.0
    
    # Normalize with training stats
    mean, std = 0.2677, 0.4220
    img_tensor = (img_array - mean) / std
    
    return img_tensor.unsqueeze(0).unsqueeze(0)

def load_model():
    """Load the trained 36-class model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model using EfficientNetModel class
    model = EfficientNetModel(num_classes=36, pretrained=False)
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, device

def test_class3():
    """Test Class 3 handwritten image"""
    print("\n" + "="*60)
    print("TESTING CLASS 3 HANDWRITTEN IMAGE")
    print("="*60 + "\n")
    
    # Find the image
    handwritten_dir = Path("HandWritten")
    class3_images = list(handwritten_dir.glob("New 3.png")) + list(handwritten_dir.glob("new 3.png")) + \
                   list(handwritten_dir.glob("3.png"))
    
    if not class3_images:
        print(f"❌ Image not found in HandWritten/ folder")
        print(f"   Tried: 'New 3.png', 'new 3.png', '3.png'")
        return
    
    image_path = class3_images[0]
    print(f"✓ Found your image: {image_path.name}")
    
    # Load model
    model, device = load_model()
    print("✓ Model loaded\n")
    
    # Preprocess and predict
    img_tensor = preprocess_exact(image_path).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = predicted.item() + 1  # Convert to 1-indexed
        confidence_pct = confidence.item() * 100
    
    # Show results
    print("TESTING YOUR CLASS 3 IMAGE")
    print("-" * 60)
    print(f"🎯 Predicted: Class {predicted_class} ({confidence_pct:.2f}% confidence)")
    
    expected_class = 3
    if predicted_class == expected_class:
        print(f"📊 Result: ✅ CORRECT!")
    else:
        print(f"📊 Result: ❌ WRONG (Expected: Class {expected_class})")
    
    # Show top 5 predictions
    print(f"\n📊 Top 5 Predictions:")
    top5_prob, top5_idx = torch.topk(probabilities[0], 5)
    for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
        class_num = idx.item() + 1
        prob_pct = prob.item() * 100
        marker = "👑" if i == 1 else f" {i}."
        expected_marker = " ← Expected!" if class_num == expected_class else ""
        print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%{expected_marker}")
    
    # Save comparison images
    print(f"\nCOMPARING WITH TRAINING DATA")
    img = Image.open(image_path)
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    img.save('HandWritten/FINAL_your_class3.png')
    
    # Load a training example
    train_img_path = Path('data/Ranjana_36_classes/train/3/3_1.png')
    if train_img_path.exists():
        train_img = Image.open(train_img_path)
        if train_img.mode == 'RGBA':
            bg = Image.new('RGB', train_img.size, (255, 255, 255))
            bg.paste(train_img, mask=train_img.split()[3])
            train_img = bg.convert('L')
        elif train_img.mode != 'L':
            train_img = train_img.convert('L')
        train_img = train_img.resize((64, 64), Image.Resampling.LANCZOS)
        train_img.save('HandWritten/FINAL_train_class3.png')
        
        print("✓ Saved comparison images:")
        print("  - HandWritten/FINAL_your_class3.png")
        print("  - HandWritten/FINAL_train_class3.png")
        
        # Calculate similarity
        your_pixels = np.array(img)
        train_pixels = np.array(train_img)
        similarity = 100 - (np.abs(your_pixels - train_pixels).mean() / 255 * 100)
        print(f"\n📊 Pixel Similarity: {similarity:.1f}%")
        print(f"   Your image mean: {your_pixels.mean():.2f}")
        print(f"   Training mean: {train_pixels.mean():.2f}")
    
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    test_class3()
