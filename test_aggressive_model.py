#!/usr/bin/env python3
"""
Test the aggressively trained model on ALL test images
"""

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import sys
from pathlib import Path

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
    print("="*70)
    print("TESTING AGGRESSIVELY TRAINED MODEL")
    print("="*70)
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
    
    # Test folders
    test_folders = {
        'YouTube': [
            ('Youtube/class_1.png', 1),
            ('Youtube/class_2.png', 2),
            ('Youtube/class_3.png', 3),
            ('Youtube/class_4.png', 4),
        ],
        'User_Pic': [
            ('User_Pic/Bruhh1.png', 1),
            ('User_Pic/Bruhh2.png', 2),
            ('User_Pic/Bruhh3.png', 3),
        ],
        'Test_Pic': [
            ('Test_Pic/1.png', 1),
            ('Test_Pic/2.png', 2),
            ('Test_Pic/3.png', 3),
            ('Test_Pic/4.png', 4),
            ('Test_Pic/5.png', 5),
            ('Test_Pic/6.png', 6),
            ('Test_Pic/7.png', 7),
        ],
        'Test (Random Names)': [
            ('Test/Screenshot from 2025-01-21 18-08-54.png', 5),
            ('Test/16:17.png', 4),
            ('Test/Bruhh1.png', 1),
            ('Test/Bruhh2.png', 2),
            ('Test/Bruhh3.png', 3),
            ('Test/Chha.png', 6),
            ('Test/Ja.png', 7),
            ('Test/Ka.png', 8),
            ('Test/Ta.png', 9),
            ('Test/Tha.png', 10),
        ]
    }
    
    total_correct = 0
    total_images = 0
    
    with torch.no_grad():
        for folder_name, images in test_folders.items():
            print(f"\n{'='*70}")
            print(f"Testing: {folder_name}")
            print(f"{'='*70}")
            
            folder_correct = 0
            folder_total = len(images)
            
            for img_path, expected_class in images:
                try:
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
                    import numpy as np
                    brightness = np.array(img).mean()
                    
                    print(f"{status} {Path(img_path).name:45s} | "
                          f"Expected: {expected_class:2d} | Predicted: {predicted_class:2d} | "
                          f"Confidence: {confidence_pct:5.1f}% | Brightness: {brightness:5.1f}")
                    
                    if is_correct:
                        folder_correct += 1
                        total_correct += 1
                    total_images += 1
                    
                except Exception as e:
                    print(f"❌ {img_path}: ERROR - {e}")
                    total_images += 1
            
            print(f"\n{folder_name} Accuracy: {folder_correct}/{folder_total} ({100*folder_correct/folder_total:.1f}%)")
    
    print(f"\n{'='*70}")
    print(f"OVERALL RESULTS")
    print(f"{'='*70}")
    print(f"Total Correct: {total_correct}/{total_images}")
    print(f"Overall Accuracy: {100*total_correct/total_images:.2f}%")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    test_model()
