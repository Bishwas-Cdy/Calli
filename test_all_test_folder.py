#!/usr/bin/env python3
"""
Test ALL images in Test folder - tell me what's wrong!
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import re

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
    
    return img_tensor.unsqueeze(0).unsqueeze(0)

def extract_class(filename):
    """Try to extract expected class from filename"""
    # Look for patterns like "Bruhh1", "New 3", etc.
    match = re.search(r'(\d+)', filename)
    if match:
        return int(match.group(1))
    return None

def test_all():
    print("\n" + "="*70)
    print("TESTING ALL IMAGES IN TEST FOLDER WITH AUGMENTED MODEL")
    print("="*70 + "\n")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    
    checkpoint = torch.load('models/New_model/efficientnet_b0_augmented_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print("✓ Model loaded\n")
    
    # Get all images
    test_dir = Path("Test")
    image_files = sorted([f for f in test_dir.glob("*") 
                         if f.suffix.lower() in ['.png', '.jpg', '.jpeg'] 
                         and 'DEBUG' not in f.name])
    
    print(f"Found {len(image_files)} images\n")
    
    results = []
    
    for img_path in image_files:
        expected = extract_class(img_path.name)
        
        print(f"{'='*70}")
        print(f"File: {img_path.name}")
        if expected:
            print(f"Expected (guessed): Class {expected}")
        else:
            print(f"Expected: UNKNOWN")
        print(f"{'='*70}")
        
        try:
            img_tensor = preprocess_image(img_path).to(device)
            
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                predicted_class = predicted.item() + 1
                confidence_pct = confidence.item() * 100
            
            correct = (predicted_class == expected) if expected else None
            
            results.append({
                'filename': img_path.name,
                'expected': expected,
                'predicted': predicted_class,
                'confidence': confidence_pct,
                'correct': correct
            })
            
            if correct is True:
                print(f"\n✅ CORRECT!")
            elif correct is False:
                print(f"\n❌ WRONG!")
            else:
                print(f"\n🤷 UNKNOWN (can't verify)")
            
            print(f"Predicted: Class {predicted_class} ({confidence_pct:.2f}%)")
            
            # Show top 5
            top5_prob, top5_idx = torch.topk(probabilities[0], 5)
            print(f"\nTop 5:")
            for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
                class_num = idx.item() + 1
                prob_pct = prob.item() * 100
                marker = "👑" if i == 1 else f" {i}."
                expected_marker = " ← Expected!" if (expected and class_num == expected) else ""
                print(f"{marker} Class {class_num:2d}: {prob_pct:6.2f}%{expected_marker}")
            print()
            
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            results.append({
                'filename': img_path.name,
                'expected': expected,
                'predicted': None,
                'confidence': 0,
                'correct': False
            })
    
    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70 + "\n")
    
    verifiable = [r for r in results if r['expected'] is not None]
    if verifiable:
        correct_count = sum(1 for r in verifiable if r['correct'])
        total = len(verifiable)
        print(f"Verifiable images: {correct_count}/{total} correct ({correct_count/total*100:.1f}%)\n")
    
    for r in results:
        if r['expected']:
            status = "✅" if r['correct'] else "❌"
            print(f"{status} {r['filename']:35s} | Expected: {r['expected']:2d} | Got: {r['predicted']:2d} ({r['confidence']:.1f}%)")
        else:
            print(f"🤷 {r['filename']:35s} | Got: {r['predicted']:2d} ({r['confidence']:.1f}%)")
    
    print("\n" + "="*70)
    
    wrong_ones = [r for r in verifiable if not r['correct']]
    if wrong_ones:
        print(f"\n⚠️  {len(wrong_ones)} IMAGES FAILED:")
        for r in wrong_ones:
            print(f"   - {r['filename']}: Expected {r['expected']}, Got {r['predicted']}")
        print("\nThese images might have:")
        print("  1. Different handwriting style than training data")
        print("  2. Poor image quality")
        print("  3. Actually be mislabeled by you")
    else:
        print("\n✅ ALL verifiable images correct!")
    
    print("="*70 + "\n")

if __name__ == "__main__":
    test_all()
