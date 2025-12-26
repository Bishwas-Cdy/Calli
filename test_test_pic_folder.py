#!/usr/bin/env python3
"""
Test all images in Test_Pic folder with augmented model
Automatically detect class from filename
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

def extract_class_from_filename(filename):
    """Extract expected class number from filename"""
    # Try to find number at start of filename
    match = re.match(r'^(\d+)', filename)
    if match:
        return int(match.group(1))
    
    # Try to find "New X" pattern
    match = re.search(r'New\s*(\d+)', filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    
    return None

def test_test_pic():
    print("\n" + "="*70)
    print("TESTING ALL IMAGES IN Test_Pic FOLDER")
    print("="*70 + "\n")
    
    # Load augmented model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    
    checkpoint = torch.load('models/New_model/efficientnet_b0_augmented_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Loaded AUGMENTED 36-class model")
    print(f"  Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%\n")
    
    # Get all image files from Test_Pic
    test_pic_dir = Path("Test_Pic")
    
    if not test_pic_dir.exists():
        print(f"❌ Test_Pic folder not found!")
        return
    
    # Find all image files
    image_files = sorted(list(test_pic_dir.glob("*.png")) + 
                        list(test_pic_dir.glob("*.jpg")) + 
                        list(test_pic_dir.glob("*.jpeg")))
    
    if not image_files:
        print(f"❌ No images found in Test_Pic folder!")
        return
    
    print(f"Found {len(image_files)} images to test\n")
    
    results = []
    
    for img_path in image_files:
        # Extract expected class from filename
        expected_class = extract_class_from_filename(img_path.name)
        
        if expected_class is None:
            print(f"⚠️  Skipping {img_path.name} - cannot determine expected class\n")
            continue
        
        print(f"{'='*70}")
        print(f"File: {img_path.name}")
        print(f"Expected: Class {expected_class}")
        print(f"{'='*70}")
        
        # Preprocess and predict
        try:
            img_tensor = preprocess_image(img_path).to(device)
            
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                predicted_class = predicted.item() + 1
                confidence_pct = confidence.item() * 100
            
            correct = predicted_class == expected_class
            results.append({
                'filename': img_path.name,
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
            
        except Exception as e:
            print(f"\n❌ Error processing image: {e}\n")
            results.append({
                'filename': img_path.name,
                'expected': expected_class,
                'predicted': None,
                'confidence': 0,
                'correct': False
            })
    
    # Summary
    print("="*70)
    print("FINAL RESULTS - Test_Pic FOLDER")
    print("="*70)
    
    correct_count = sum(1 for r in results if r['correct'])
    total = len(results)
    
    if total > 0:
        print(f"\n📊 Overall Accuracy: {correct_count}/{total} ({correct_count/total*100:.1f}%)\n")
        
        # Show all results
        for r in results:
            status = "✅" if r['correct'] else "❌"
            if r['predicted'] is not None:
                print(f"{status} {r['filename']:20s} | Expected: Class {r['expected']:2d} | Got: Class {r['predicted']:2d} ({r['confidence']:6.2f}%)")
            else:
                print(f"{status} {r['filename']:20s} | Expected: Class {r['expected']:2d} | ERROR")
        
        print("\n" + "="*70)
        
        if correct_count == total:
            print("🎉 PERFECT! All test images recognized correctly!")
        elif correct_count > total * 0.8:
            print("✅ Excellent! Most test images recognized correctly!")
        elif correct_count > total * 0.5:
            print("⚠️  Good, but some images failed. Check failed cases.")
        else:
            print("❌ Many images failed. Check image quality or labels.")
        
        print("="*70 + "\n")
    else:
        print("\n⚠️  No valid test images found!\n")

if __name__ == "__main__":
    test_test_pic()
