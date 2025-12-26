#!/usr/bin/env python3
"""
Test NEW 36-class model on HandWritten images from YouTube video
"""

import torch
import sys
from pathlib import Path
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_image(image_path):
    """EXACT same preprocessing as training - NO INVERSION!"""
    img = Image.open(image_path)
    
    # Handle RGBA like training does
    if img.mode == 'RGBA':
        background = Image.new('RGB', img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background.convert('L')
    elif img.mode != 'L':
        img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Convert to tensor [0-1] - NO INVERSION!
    img_array = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(64, 64) / 255.0
    
    # Normalize with dataset stats (same as training)
    mean = 0.2677
    std = 0.4220
    img_tensor = (img_array - mean) / std
    
    # Add dimensions
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    
    return img_tensor

def test_handwritten_images():
    """Test model on HandWritten folder images"""
    
    print("\n" + "="*80)
    print("🖊️  TESTING NEW 36-CLASS MODEL ON HANDWRITTEN IMAGES (YouTube Video)")
    print("="*80)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False, model_name='efficientnet_b0')
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded: models/New_model/efficientnet_b0_best.pth")
    print(f"✓ Device: {device}")
    
    # Get all images from HandWritten folder
    handwritten_dir = Path("HandWritten")
    images = list(handwritten_dir.glob("*.png")) + list(handwritten_dir.glob("*.jpg")) + list(handwritten_dir.glob("*.jpeg"))
    
    if not images:
        print("\n⚠️  No images found in HandWritten folder!")
        return
    
    print(f"✓ Found {len(images)} image(s) to test\n")
    
    print("="*80)
    print("RESULTS")
    print("="*80)
    
    with torch.no_grad():
        for img_path in sorted(images):
            # Try to get expected class from filename
            filename = img_path.stem
            try:
                expected_class = int(filename.split('.')[0].split('_')[0])
            except:
                expected_class = None
            
            print(f"\n{'='*80}")
            print(f"📄 Image: {img_path.name}")
            if expected_class:
                print(f"📌 Expected Class: {expected_class}")
            print(f"{'='*80}")
            
            # Preprocess and predict
            img_tensor = preprocess_image(img_path).to(device)
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            
            # Get top 5 predictions
            top5_prob, top5_idx = torch.topk(probabilities, k=min(5, 36))
            
            # Adjust class IDs (model outputs 0-35, real classes are 1-36)
            top5_classes = top5_idx[0].cpu().numpy() + 1
            top5_probs = top5_prob[0].cpu().numpy() * 100
            
            predicted_class = top5_classes[0]
            confidence = top5_probs[0]
            
            # Check if correct
            if expected_class:
                is_correct = predicted_class == expected_class
                status = "✅ CORRECT!" if is_correct else "❌ WRONG!"
                print(f"\n🎯 Predicted: Class {predicted_class} ({confidence:.2f}% confidence)")
                print(f"📊 Result: {status}")
            else:
                print(f"\n🎯 Predicted: Class {predicted_class} ({confidence:.2f}% confidence)")
            
            print(f"\n📊 Top 5 Predictions:")
            for i, (cls, prob) in enumerate(zip(top5_classes, top5_probs), 1):
                marker = "👑" if i == 1 else f"{i}."
                correct_marker = " ← Expected!" if cls == expected_class else ""
                print(f"   {marker} Class {cls:2d}: {prob:6.2f}%{correct_marker}")
    
    print("\n" + "="*80)
    print("✅ TESTING COMPLETE!")
    print("="*80 + "\n")

if __name__ == "__main__":
    test_handwritten_images()
