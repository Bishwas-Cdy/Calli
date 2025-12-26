#!/usr/bin/env python3
"""
Blind test - Predict class for images with random/unknown names
No expected class needed - just tell me what each image is!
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

def blind_test(folder="Test_Pic"):
    print("\n" + "="*70)
    print("BLIND TEST - PREDICTING CLASSES FOR UNKNOWN IMAGES")
    print("="*70 + "\n")
    
    # Load augmented model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False)
    
    checkpoint = torch.load('models/New_model/efficientnet_b0_augmented_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Loaded AUGMENTED 36-class model\n")
    
    # Get all image files from folder
    test_dir = Path(folder)
    
    if not test_dir.exists():
        print(f"❌ Folder '{folder}' not found!")
        return
    
    # Find all image files
    image_files = sorted(list(test_dir.glob("*.png")) + 
                        list(test_dir.glob("*.jpg")) + 
                        list(test_dir.glob("*.jpeg")))
    
    if not image_files:
        print(f"❌ No images found in '{folder}' folder!")
        return
    
    print(f"Found {len(image_files)} images. Let me identify them...\n")
    print("="*70)
    
    results = []
    
    for img_path in image_files:
        print(f"\n📸 Image: {img_path.name}")
        print("-" * 70)
        
        try:
            # Preprocess and predict
            img_tensor = preprocess_image(img_path).to(device)
            
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                predicted_class = predicted.item() + 1
                confidence_pct = confidence.item() * 100
            
            results.append({
                'filename': img_path.name,
                'class': predicted_class,
                'confidence': confidence_pct
            })
            
            # Show prediction
            print(f"🎯 This is: CLASS {predicted_class}")
            print(f"📊 Confidence: {confidence_pct:.2f}%")
            
            # Show top 5 predictions
            top5_prob, top5_idx = torch.topk(probabilities[0], 5)
            print(f"\nAlternative possibilities:")
            for i, (prob, idx) in enumerate(zip(top5_prob, top5_idx), 1):
                if i == 1:
                    continue  # Skip first as we already showed it
                class_num = idx.item() + 1
                prob_pct = prob.item() * 100
                if prob_pct > 1.0:  # Only show if probability > 1%
                    print(f"  {i}. Class {class_num:2d}: {prob_pct:.2f}%")
            
        except Exception as e:
            print(f"❌ Error processing image: {e}")
            results.append({
                'filename': img_path.name,
                'class': None,
                'confidence': 0
            })
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY - ALL PREDICTIONS")
    print("="*70 + "\n")
    
    for r in results:
        if r['class'] is not None:
            confidence_bar = "█" * int(r['confidence'] / 5)  # Visual confidence bar
            print(f"📄 {r['filename']:25s} → CLASS {r['class']:2d}  ({r['confidence']:6.2f}%) {confidence_bar}")
        else:
            print(f"📄 {r['filename']:25s} → ERROR")
    
    print("\n" + "="*70)
    print("✅ Blind test complete!")
    print(f"Identified {len([r for r in results if r['class'] is not None])}/{len(results)} images successfully")
    print("="*70 + "\n")

if __name__ == "__main__":
    import sys
    
    # Allow custom folder as argument
    folder = sys.argv[1] if len(sys.argv) > 1 else "Test_Pic"
    blind_test(folder)
