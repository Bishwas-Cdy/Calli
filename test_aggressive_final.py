#!/usr/bin/env python3
"""
Test the aggressively trained model on existing Test folder images
"""

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_image(img_path, mean=0.2677, std=0.4220):
    """Preprocess exactly like training"""
    img = Image.open(img_path)
    
    # Convert RGBA to RGB if needed
    if img.mode == 'RGBA':
        background = Image.new('RGB', img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background
    
    # Convert to grayscale
    img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Convert to tensor and normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[mean], std=[std])
    ])
    
    return transform(img).unsqueeze(0)

def test_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("="*80)
    print("TESTING AGGRESSIVELY TRAINED MODEL ON ALL TEST IMAGES")
    print("="*80)
    print(f"\nUsing device: {device}")
    
    # Load model
    model_path = "models/Fine_Tunned/efficientnet_b0_aggressive_best.pth"
    print(f"\nLoading model: {model_path}")
    
    model = EfficientNetModel(num_classes=36)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded (trained val_acc: {checkpoint['val_acc']:.2f}%)")
    
    # Test images with expected classes
    test_images = [
        ('Test/16:17.png', 4, 'Medium brightness - PREVIOUSLY FAILED'),
        ('Test/Screenshot_27-Oct_16-19-35_30348.png', 5, 'Medium brightness - PREVIOUSLY FAILED'),
        ('Test/Bruhh1.png', 1, 'Light brightness - worked before'),
        ('Test/Bruhh2.png', 2, 'Light brightness - worked before'),
        ('Test/Bruhh13.png', 13, 'Unknown brightness'),
        ('Test/BruhhNew 1.png', 1, 'Unknown brightness'),
        ('Test/BruhhNew 3.png', 3, 'Unknown brightness'),
        ('Test/Bruhh1.jpeg', 1, 'JPEG format'),
        ('Test/Bruhh3.jpeg', 3, 'JPEG format'),
        ('Test/. 7.jpeg', 7, 'JPEG format'),
    ]
    
    print(f"\n{'='*80}")
    print(f"Testing {len(test_images)} images from Test folder")
    print(f"{'='*80}\n")
    
    total_correct = 0
    total_images = 0
    
    with torch.no_grad():
        for img_path, expected_class, note in test_images:
            try:
                # Check if file exists
                if not Path(img_path).exists():
                    print(f"❌ {Path(img_path).name:40s} | SKIPPED - File not found")
                    continue
                
                # Preprocess
                img_tensor = preprocess_image(img_path).to(device)
                
                # Predict
                outputs = model(img_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                predicted_class = predicted.item() + 1  # Convert to 1-indexed
                confidence_pct = confidence.item() * 100
                
                # Check result
                is_correct = (predicted_class == expected_class)
                status = "✅" if is_correct else "❌"
                
                # Get image brightness
                img = Image.open(img_path).convert('L')
                brightness = np.array(img).mean()
                
                print(f"{status} {Path(img_path).name:40s} | "
                      f"Exp: {expected_class:2d} | Pred: {predicted_class:2d} | "
                      f"Conf: {confidence_pct:5.1f}% | Bright: {brightness:6.1f} | {note}")
                
                if is_correct:
                    total_correct += 1
                total_images += 1
                    
            except Exception as e:
                print(f"❌ {Path(img_path).name:40s} | ERROR: {e}")
    
    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"Correct: {total_correct}/{total_images}")
    print(f"Accuracy: {100*total_correct/total_images:.2f}%" if total_images > 0 else "No images tested")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    test_model()
