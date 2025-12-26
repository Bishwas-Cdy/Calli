#!/usr/bin/env python3
"""
Test User_Pic professional calligraphy images with augmented model
"""

import torch
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_image(image_path):
    """Standard preprocessing"""
    img = Image.open(image_path)
    
    # Handle RGBA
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
    
    # Normalize
    mean, std = 0.2677, 0.4220
    img_tensor = (img_array - mean) / std
    
    return img_tensor.unsqueeze(0).unsqueeze(0)

def test_user_pic():
    print("\n" + "="*70)
    print("TESTING USER_PIC PROFESSIONAL CALLIGRAPHY WITH AUGMENTED MODEL")
    print("="*70 + "\n")
    
    # Load augmented model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    
    checkpoint = torch.load('models/New_model/efficientnet_b0_augmented_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Loaded AUGMENTED model")
    print(f"  Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%\n")
    
    # Test cases from User_Pic
    user_pic_dir = Path("User_Pic")
    
    test_cases = [
        ("1.jpeg", 1, "Professional Class 1"),
        ("3.jpeg", 3, "Professional Class 3"),
        ("13.png", 13, "Professional Class 13"),
    ]
    
    results = []
    
    for filename, expected_class, label in test_cases:
        img_path = user_pic_dir / filename
        
        if not img_path.exists():
            print(f"⚠️  Skipping {label} - file not found\n")
            continue
        
        print(f"{'='*70}")
        print(f"Testing: {label}")
        print(f"File: {filename}")
        print(f"Expected: Class {expected_class}")
        print(f"{'='*70}")
        
        # Preprocess and predict
        img_tensor = preprocess_image(img_path).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item() + 1
            confidence_pct = confidence.item() * 100
        
        correct = predicted_class == expected_class
        results.append({
            'label': label,
            'filename': filename,
            'expected': expected_class,
            'predicted': predicted_class,
            'confidence': confidence_pct,
            'correct': correct
        })
        
        # Show result
        if correct:
            print(f"\n✅ CORRECT!")
        else:
            print(f"\n❌ WRONG!")
        
        print(f"Predicted: Class {predicted_class} ({confidence_pct:.2f}% confidence)")
        
        # Show top 5 predictions
        top5_prob, top5_idx = torch.topk(probabilities[0], 5)
        print(f"\nTop 5 predictions:")
        for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
            class_num = idx.item() + 1
            prob_pct = prob.item() * 100
            marker = "👑" if i == 1 else f" {i}."
            expected_marker = " ← Expected!" if class_num == expected_class else ""
            print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%{expected_marker}")
        print()
    
    # Summary
    print("="*70)
    print("PROFESSIONAL CALLIGRAPHY RESULTS")
    print("="*70)
    
    correct_count = sum(1 for r in results if r['correct'])
    total = len(results)
    
    print(f"\n📊 Overall Accuracy: {correct_count}/{total} ({correct_count/total*100:.1f}%)\n")
    
    for r in results:
        status = "✅" if r['correct'] else "❌"
        print(f"{status} {r['label']}")
        print(f"   Expected: Class {r['expected']}, Got: Class {r['predicted']} ({r['confidence']:.1f}%)")
    
    print("\n" + "="*70)
    
    if correct_count == total:
        print("🎉 PERFECT! Professional calligraphy recognized correctly!")
    elif correct_count > 0:
        print("⚠️  Partial success. Professional calligraphy style is still different")
        print("   from training data's handwritten style.")
    else:
        print("❌ Professional calligraphy style is too different from handwritten")
        print("   training data. This is expected - they are very different styles!")
    
    print("="*70 + "\n")

if __name__ == "__main__":
    test_user_pic()
