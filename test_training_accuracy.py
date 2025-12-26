#!/usr/bin/env python3
"""
Test the NEW 36-class model on its own TRAINING DATA
This will tell us if the model is actually working or broken
"""

import torch
import sys
from pathlib import Path
from PIL import Image
import random

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from models import EfficientNetModel

def preprocess_image(image_path):
    """Same preprocessing as test_new_model.py"""
    img = Image.open(image_path)
    
    # Convert to grayscale
    if img.mode != 'L':
        img = img.convert('L')
    
    # Resize to 64x64
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Convert to tensor [0-1]
    img_array = torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(64, 64) / 255.0
    
    # Contrast adjustment
    mean_intensity = img_array.mean().item()
    if mean_intensity > 0.5:
        img_array = img_array * 0.6
    
    # Normalize with dataset stats
    mean = 0.2677
    std = 0.4220
    img_tensor = (img_array - mean) / std
    
    # Add dimensions
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    
    return img_tensor

def test_training_data():
    """Test model on its own training data"""
    
    print("\n" + "="*80)
    print("TESTING NEW 36-CLASS MODEL ON TRAINING DATA")
    print("="*80)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = EfficientNetModel(num_classes=36, pretrained=False, model_name='efficientnet_b0')
    checkpoint = torch.load('models/New_model/efficientnet_b0_best.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded from: models/New_model/efficientnet_b0_best.pth")
    print(f"✓ Device: {device}")
    
    # Test classes 1, 3, 13 (10 images each)
    test_classes = [1, 3, 13]
    data_dir = Path("data/Ranjana_36_classes/1 Training")
    
    total_correct = 0
    total_tested = 0
    
    with torch.no_grad():
        for class_num in test_classes:
            class_dir = data_dir / str(class_num)
            
            if not class_dir.exists():
                print(f"\n⚠️  Class {class_num} directory not found!")
                continue
            
            # Get all images
            images = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg"))
            
            # Test 10 random images
            test_images = random.sample(images, min(10, len(images)))
            
            correct = 0
            print(f"\n{'='*80}")
            print(f"Class {class_num}: Testing {len(test_images)} training images")
            print(f"{'='*80}")
            
            for img_path in test_images:
                img_tensor = preprocess_image(img_path).to(device)
                outputs = model(img_tensor)
                predicted_class = torch.argmax(outputs, dim=1).item() + 1  # +1 because model outputs 0-35
                
                is_correct = predicted_class == class_num
                correct += int(is_correct)
                total_tested += 1
                
                status = "✓" if is_correct else "✗"
                print(f"  {status} {img_path.name}: Predicted {predicted_class}, Expected {class_num}")
            
            accuracy = (correct / len(test_images)) * 100
            total_correct += correct
            
            print(f"\n  Accuracy: {correct}/{len(test_images)} = {accuracy:.1f}%")
    
    overall_accuracy = (total_correct / total_tested) * 100
    print(f"\n{'='*80}")
    print(f"OVERALL ACCURACY: {total_correct}/{total_tested} = {overall_accuracy:.1f}%")
    print(f"{'='*80}\n")
    
    if overall_accuracy < 90:
        print("⚠️  WARNING: Model accuracy on training data is LOW!")
        print("   The model might not be trained correctly.")
    else:
        print("✅ Model works well on training data!")
        print("   The issue might be with your User_Pic images.")

if __name__ == "__main__":
    test_training_data()
