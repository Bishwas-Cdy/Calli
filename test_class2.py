#!/usr/bin/env python3
"""
Test Class 2 handwritten image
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

def test_class2():
    print("\n" + "="*80)
    print("TESTING CLASS 2 HANDWRITTEN IMAGE")
    print("="*80)
    
    # Find class 2 image
    handwritten_dir = Path("HandWritten")
    class2_images = list(handwritten_dir.glob("2.png")) + list(handwritten_dir.glob("2.jpg")) + \
                   list(handwritten_dir.glob("New 2.png")) + list(handwritten_dir.glob("*class2*"))
    
    if not class2_images:
        print("\n⚠️  No Class 2 image found in HandWritten folder!")
        print("   Please add a Class 2 image named '2.png' or 'New 2.png'")
        return
    
    your_class2 = class2_images[0]
    print(f"\n✓ Found your image: {your_class2.name}")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False, model_name='efficientnet_b0')
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded")
    
    # Test your image
    print(f"\n{'='*80}")
    print(f"TESTING YOUR CLASS 2 IMAGE")
    print(f"{'='*80}")
    
    with torch.no_grad():
        img_tensor = preprocess_exact(your_class2).to(device)
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        top5_prob, top5_idx = torch.topk(probs, 5)
        
        predicted = top5_idx[0][0].item() + 1
        confidence = top5_prob[0][0].item() * 100
        
        print(f"\n🎯 Predicted: Class {predicted} ({confidence:.2f}% confidence)")
        
        if predicted == 2:
            print(f"📊 Result: ✅ CORRECT!")
        else:
            print(f"📊 Result: ❌ WRONG! Should be Class 2")
        
        print(f"\n📊 Top 5 Predictions:")
        for i, (prob, idx) in enumerate(zip(top5_prob[0], top5_idx[0])):
            cls = idx.item() + 1
            marker = "👑" if i == 0 else f"  {i+1}."
            check = " ← Expected!" if cls == 2 else ""
            print(f"{marker} Class {cls:2d}: {prob.item()*100:6.2f}%{check}")
    
    # Compare with training data
    print(f"\n{'='*80}")
    print(f"COMPARING WITH TRAINING DATA")
    print(f"{'='*80}")
    
    # Load and save comparison images
    your_img = Image.open(your_class2)
    if your_img.mode == 'RGBA':
        bg = Image.new('RGB', your_img.size, (255, 255, 255))
        bg.paste(your_img, mask=your_img.split()[3])
        your_img = bg.convert('L')
    elif your_img.mode != 'L':
        your_img = your_img.convert('L')
    your_img = your_img.resize((64, 64), Image.Resampling.LANCZOS)
    
    train_class2 = Image.open('data/Ranjana_36_classes/1 Training/2/2 (1).png')
    if train_class2.mode == 'RGBA':
        bg = Image.new('RGB', train_class2.size, (255, 255, 255))
        bg.paste(train_class2, mask=train_class2.split()[3])
        train_class2 = bg.convert('L')
    elif train_class2.mode != 'L':
        train_class2 = train_class2.convert('L')
    
    your_img.save('HandWritten/FINAL_your_class2.png')
    train_class2.save('HandWritten/FINAL_train_class2.png')
    
    # If predicted wrong, save that class too
    if predicted != 2:
        wrong_class_img = Image.open(f'data/Ranjana_36_classes/1 Training/{predicted}/{predicted} (1).png')
        if wrong_class_img.mode == 'RGBA':
            bg = Image.new('RGB', wrong_class_img.size, (255, 255, 255))
            bg.paste(wrong_class_img, mask=wrong_class_img.split()[3])
            wrong_class_img = bg.convert('L')
        elif wrong_class_img.mode != 'L':
            wrong_class_img = wrong_class_img.convert('L')
        wrong_class_img.save(f'HandWritten/FINAL_train_class{predicted}.png')
        
        print(f"\n✓ Saved comparison images:")
        print(f"  - HandWritten/FINAL_your_class2.png")
        print(f"  - HandWritten/FINAL_train_class2.png (correct)")
        print(f"  - HandWritten/FINAL_train_class{predicted}.png (model prediction)")
    else:
        print(f"\n✓ Saved comparison images:")
        print(f"  - HandWritten/FINAL_your_class2.png")
        print(f"  - HandWritten/FINAL_train_class2.png")
    
    # Pixel comparison
    your_arr = np.array(your_img)
    train_arr = np.array(train_class2)
    diff = np.abs(your_arr.astype(float) - train_arr.astype(float))
    similarity = 100 * (1 - diff.mean() / 255)
    
    print(f"\n📊 Pixel Similarity: {similarity:.1f}%")
    print(f"   Your image mean: {your_arr.mean():.2f}")
    print(f"   Training mean: {train_arr.mean():.2f}")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    test_class2()
