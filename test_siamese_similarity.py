#!/usr/bin/env python3
"""
Test Siamese Network - Calculate similarity between two images
Shows how Branch 2 works
"""

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from siamese_network import SiameseNetwork

def preprocess_image(img_path, mean=0.2677, std=0.4220):
    """Preprocess image for siamese network"""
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

def calculate_similarity(model, img1_path, img2_path, device):
    """
    Calculate similarity between two images
    
    Returns:
        distance: Euclidean distance (lower = more similar)
        similarity_score: 0-100% (higher = more similar)
        prediction: "Similar" or "Different"
    """
    # Preprocess both images
    img1_tensor = preprocess_image(img1_path).to(device)
    img2_tensor = preprocess_image(img2_path).to(device)
    
    # Get embeddings
    with torch.no_grad():
        emb1, emb2 = model(img1_tensor, img2_tensor)
        
        # Calculate Euclidean distance
        distance = F.pairwise_distance(emb1, emb2).item()
        
        # Convert to similarity score (0-100%)
        # Distance threshold is 1.0 (from training)
        # Lower distance = higher similarity
        similarity_score = max(0, 100 * (1 - distance / 2.0))
        
        # Prediction based on threshold
        prediction = "Similar (Same Class)" if distance < 1.0 else "Different (Different Classes)"
    
    return distance, similarity_score, prediction

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*80)
    print("SIAMESE NETWORK SIMILARITY TESTER")
    print("="*80)
    print(f"Device: {device}\n")
    
    # Load model
    model_path = "models/Fine_Tunned/siamese_efficientnet_b0_aggressive_best.pth"
    print(f"Loading Siamese model: {model_path}")
    
    model = SiameseNetwork(backbone='efficientnet_b0', embedding_dim=128)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded (Val Accuracy: {checkpoint['val_acc']:.2f}%)")
    print("="*80)
    print("\nThis will compare TWO images and tell you how similar they are.")
    print("Lower distance = More similar strokes/handwriting")
    print("="*80)
    
    while True:
        print("\n" + "-"*80)
        
        # Get first image
        img1_input = input("\nFirst image path (or 'quit'): ").strip().strip("'\"")
        if img1_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not img1_input or not Path(img1_input).exists():
            print(f"❌ File not found: {img1_input}")
            continue
        
        # Get second image
        img2_input = input("Second image path: ").strip().strip("'\"")
        if not img2_input or not Path(img2_input).exists():
            print(f"❌ File not found: {img2_input}")
            continue
        
        # Calculate similarity
        print(f"\n🔍 Comparing:")
        print(f"   Image 1: {Path(img1_input).name}")
        print(f"   Image 2: {Path(img2_input).name}")
        
        try:
            distance, similarity_score, prediction = calculate_similarity(
                model, img1_input, img2_input, device
            )
            
            print(f"\n📊 RESULTS:")
            print(f"   Euclidean Distance: {distance:.4f}")
            print(f"   Similarity Score: {similarity_score:.1f}%")
            print(f"   Prediction: {prediction}")
            
            print(f"\n💡 What this means:")
            if distance < 0.5:
                print(f"   🎯 Extremely similar - Almost identical handwriting!")
            elif distance < 1.0:
                print(f"   ✅ Similar - Same class, good handwriting match")
            elif distance < 1.5:
                print(f"   ⚠️  Somewhat similar - Might be same class but different style")
            else:
                print(f"   ❌ Very different - Likely different classes or poor handwriting")
            
        except Exception as e:
            print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
