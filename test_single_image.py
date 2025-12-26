#!/usr/bin/env python3
"""
Interactive test script for single images
You provide the image path, it predicts the class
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

def predict_image(model, img_path, device):
    """Predict class for a single image"""
    try:
        # Preprocess
        img_tensor = preprocess_image(img_path).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            
            # Get top 3 predictions
            top3_prob, top3_idx = torch.topk(probabilities, 3)
            
            # Get image info
            img = Image.open(img_path).convert('L')
            brightness = np.array(img).mean()
            
            return {
                'success': True,
                'predictions': [
                    {
                        'class': idx.item() + 1,  # 1-indexed
                        'confidence': prob.item() * 100
                    }
                    for prob, idx in zip(top3_prob[0], top3_idx[0])
                ],
                'brightness': brightness,
                'size': img.size
            }
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*70)
    print("RANJANA LIPI CHARACTER CLASSIFIER - INTERACTIVE TESTER")
    print("="*70)
    print(f"Device: {device}")
    
    # Load model
    model_path = "models/Fine_Tunned/efficientnet_b0_aggressive_best.pth"
    print(f"Loading model: {model_path}")
    
    model = EfficientNetModel(num_classes=36)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded (Val Accuracy: {checkpoint['val_acc']:.2f}%)")
    print("="*70)
    print("\nEnter image path to test (or 'quit' to exit)")
    print("You can use absolute or relative paths")
    print("Examples: Test/Bruhh1.png, /home/user/image.jpg, ../image.png")
    print("="*70)
    
    while True:
        print("\n" + "-"*70)
        img_input = input("\nImage path: ").strip()
        
        # Remove quotes that might come from drag-and-drop
        img_input = img_input.strip("'\"")
        
        if img_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not img_input:
            print("⚠️  Please enter an image path")
            continue
        
        # Check if file exists - try both as-is and relative to current directory
        img_path = Path(img_input)
        if not img_path.exists():
            # Try relative to script location
            script_dir = Path(__file__).parent
            img_path = script_dir / img_input
            if not img_path.exists():
                print(f"❌ File not found!")
                print(f"   Tried: {img_input}")
                print(f"   Also tried: {img_path}")
                print(f"   Current directory: {Path.cwd()}")
                continue
        
        # Predict
        print(f"\n🔍 Analyzing: {img_path.name}")
        result = predict_image(model, str(img_path), device)
        
        if result['success']:
            print(f"\n📊 Image Info:")
            print(f"   Size: {result['size'][0]}x{result['size'][1]}")
            print(f"   Brightness: {result['brightness']:.1f}")
            
            print(f"\n🎯 Predictions:")
            for i, pred in enumerate(result['predictions'], 1):
                emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
                print(f"   {emoji} Class {pred['class']:2d} - {pred['confidence']:5.1f}% confidence")
            
            print(f"\n✅ PREDICTED CLASS: {result['predictions'][0]['class']}")
        else:
            print(f"\n❌ Error: {result['error']}")

if __name__ == "__main__":
    main()
