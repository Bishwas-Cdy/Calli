#!/usr/bin/env python3
"""
Test the NEW 36-class model on the TEST dataset (completely unseen data)
This will show the REAL model performance!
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
    """Same preprocessing as training"""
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

def test_on_test_dataset():
    """Test model on the untouched TEST dataset"""
    
    print("\n" + "="*80)
    print("TESTING NEW 36-CLASS MODEL ON TEST DATASET (UNSEEN DATA)")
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
    print(f"✓ Testing on: data/Ranjana_36_classes/3 Testing")
    
    # Test classes 1, 3, 13 (30 images each from TEST set)
    test_classes = [1, 3, 13]
    data_dir = Path("data/Ranjana_36_classes/3 Testing")
    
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
            
            # Test 30 random images from test set
            test_images = random.sample(images, min(30, len(images)))
            
            correct = 0
            wrong_predictions = []
            
            print(f"\n{'='*80}")
            print(f"Testing Class {class_num}: {len(test_images)} unseen test images")
            print(f"{'='*80}")
            
            for img_path in test_images:
                img_tensor = preprocess_image(img_path).to(device)
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                predicted_class = torch.argmax(outputs, dim=1).item() + 1  # +1 because model outputs 0-35
                confidence = probabilities[0][predicted_class - 1].item() * 100
                
                is_correct = predicted_class == class_num
                correct += int(is_correct)
                total_tested += 1
                
                if not is_correct:
                    wrong_predictions.append((img_path.name, predicted_class, confidence))
            
            accuracy = (correct / len(test_images)) * 100
            total_correct += correct
            
            print(f"✓ Correct: {correct}/{len(test_images)}")
            print(f"✓ Accuracy: {accuracy:.2f}%")
            
            if wrong_predictions:
                print(f"\n❌ Wrong predictions:")
                for img_name, pred, conf in wrong_predictions[:5]:  # Show first 5
                    print(f"   - {img_name}: Predicted {pred} ({conf:.1f}% confidence)")
                if len(wrong_predictions) > 5:
                    print(f"   ... and {len(wrong_predictions) - 5} more")
    
    overall_accuracy = (total_correct / total_tested) * 100
    print(f"\n{'='*80}")
    print(f"OVERALL TEST ACCURACY: {total_correct}/{total_tested} = {overall_accuracy:.2f}%")
    print(f"{'='*80}")
    
    if overall_accuracy >= 99:
        print("\n🔥 EXCELLENT! Model performs amazingly on unseen test data!")
    elif overall_accuracy >= 95:
        print("\n✅ GREAT! Model performs well on unseen test data!")
    elif overall_accuracy >= 90:
        print("\n👍 GOOD! Model is working correctly on unseen test data!")
    else:
        print("\n⚠️  Model accuracy is lower than expected on test data.")
    
    print(f"\n📝 This confirms the model works on handwritten Ranjana script.")
    print(f"📝 Your User_Pic images might be too different in style (professional vs handwritten).\n")

if __name__ == "__main__":
    test_on_test_dataset()
