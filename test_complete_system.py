#!/usr/bin/env python3
"""
Test user's handwriting against reference images
Shows which reference it's most similar to
"""

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import sys
from pathlib import Path
import random

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from siamese_network import SiameseNetwork
from models import EfficientNetModel

def preprocess_image(img_path, mean=0.2677, std=0.4220):
    """Preprocess image"""
    img = Image.open(img_path)
    
    if img.mode == 'RGBA':
        background = Image.new('RGB', img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])
        img = background
    
    img = img.convert('L')
    img = img.resize((64, 64), Image.Resampling.LANCZOS)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[mean], std=[std])
    ])
    
    return transform(img).unsqueeze(0)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("="*80)
    print("COMPLETE SYSTEM TEST: CLASSIFICATION + SIMILARITY")
    print("="*80)
    print(f"Device: {device}\n")
    
    # Load Branch 1 (Classification)
    print("Loading Branch 1 (Classification)...")
    clf_model = EfficientNetModel(num_classes=36)
    clf_checkpoint = torch.load('models/Fine_Tunned/efficientnet_b0_aggressive_best.pth', map_location=device)
    clf_model.load_state_dict(clf_checkpoint['model_state_dict'])
    clf_model = clf_model.to(device)
    clf_model.eval()
    print(f"✓ Classification model loaded (Val Acc: {clf_checkpoint['val_acc']:.2f}%)")
    
    # Load Branch 2 (Similarity)
    print("\nLoading Branch 2 (Similarity)...")
    sim_model = SiameseNetwork(backbone='efficientnet_b0', embedding_dim=128)
    sim_checkpoint = torch.load('models/Fine_Tunned/siamese_efficientnet_b0_aggressive_best.pth', map_location=device)
    sim_model.load_state_dict(sim_checkpoint['model_state_dict'])
    sim_model = sim_model.to(device)
    sim_model.eval()
    print(f"✓ Similarity model loaded (Val Acc: {sim_checkpoint['val_acc']:.2f}%)")
    
    print("="*80)
    print("\nEnter your handwritten character image path")
    print("="*80)
    
    while True:
        print("\n" + "-"*80)
        user_img = input("\nYour handwriting path (or 'quit'): ").strip().strip("'\"")
        
        if user_img.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not user_img or not Path(user_img).exists():
            print(f"❌ File not found: {user_img}")
            continue
        
        try:
            print(f"\n🔍 Analyzing: {Path(user_img).name}")
            
            # Step 1: Classify (Branch 1)
            user_tensor = preprocess_image(user_img).to(device)
            
            with torch.no_grad():
                outputs = clf_model(user_tensor)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                predicted_class = predicted.item() + 1
                confidence_pct = confidence.item() * 100
            
            print(f"\n📋 BRANCH 1 - CLASSIFICATION:")
            print(f"   Predicted Class: {predicted_class}")
            print(f"   Confidence: {confidence_pct:.1f}%")
            
            # Step 2: Compare with reference images (Branch 2)
            print(f"\n🔄 BRANCH 2 - SIMILARITY COMPARISON:")
            print(f"   Comparing with Class {predicted_class} reference images...")
            
            # Get 5 random reference images from predicted class
            class_dir = Path(f'data/Ranjana_36_classes/1 Training/{predicted_class}')
            if not class_dir.exists():
                print(f"   ⚠️  Reference directory not found: {class_dir}")
                continue
            
            reference_images = list(class_dir.glob('*.png'))[:5]
            
            if not reference_images:
                print(f"   ⚠️  No reference images found")
                continue
            
            print(f"   Testing against {len(reference_images)} reference images...")
            
            similarities = []
            for ref_img in reference_images:
                ref_tensor = preprocess_image(ref_img).to(device)
                
                with torch.no_grad():
                    emb1, emb2 = sim_model(user_tensor, ref_tensor)
                    distance = F.pairwise_distance(emb1, emb2).item()
                    similarity = max(0, 100 * (1 - distance / 2.0))
                
                similarities.append((ref_img.name, distance, similarity))
            
            # Sort by distance (lower = more similar)
            similarities.sort(key=lambda x: x[1])
            
            print(f"\n   📊 Similarity Results:")
            for i, (ref_name, dist, sim) in enumerate(similarities, 1):
                emoji = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "  "
                print(f"   {emoji} {ref_name:30s} | Distance: {dist:.4f} | Similarity: {sim:.1f}%")
            
            # Overall assessment
            avg_distance = sum(s[1] for s in similarities) / len(similarities)
            avg_similarity = sum(s[2] for s in similarities) / len(similarities)
            
            print(f"\n✨ OVERALL ASSESSMENT:")
            print(f"   Average Distance: {avg_distance:.4f}")
            print(f"   Average Similarity: {avg_similarity:.1f}%")
            
            if avg_distance < 0.5:
                print(f"   🎯 Excellent! Your handwriting closely matches the reference")
            elif avg_distance < 1.0:
                print(f"   ✅ Good! Your handwriting is similar to the reference")
            elif avg_distance < 1.5:
                print(f"   ⚠️  Fair. Your handwriting has some differences from reference")
            else:
                print(f"   ❌ Needs improvement. Handwriting differs significantly from reference")
            
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
