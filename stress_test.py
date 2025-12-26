"""
STRESS TEST: Real-world validation of the model
Test edge cases, misclassifications, and actual usability

Author: Bishwas
Date: October 19, 2025
"""

import sys
sys.path.insert(0, 'src')

import torch
import numpy as np
from pathlib import Path
import random
from tqdm import tqdm
from collections import defaultdict

from inference import RanjanaInference
from data_loader import get_data_loaders


def test_random_samples(inference, num_samples=100):
    """Test on random samples from test set"""
    print("\n" + "="*70)
    print(" TEST 1: Random Sample Accuracy")
    print("="*70)
    
    _, _, test_loader = get_data_loaders(batch_size=1, num_workers=0)
    
    correct = 0
    total = 0
    confidences = []
    
    # Test samples directly from dataloader
    print(f"Testing {num_samples} random samples...")
    
    for images, labels in tqdm(test_loader, total=num_samples):
        if total >= num_samples:
            break
        
        true_label = labels[0].item()
        
        # Run inference directly on tensor
        with torch.no_grad():
            outputs = inference.model(images.to(inference.device))
            probs = torch.nn.functional.softmax(outputs, dim=1)
            pred_label = outputs.argmax(dim=1).item()
            confidence = probs[0, pred_label].item()
        
        if pred_label == true_label:
            correct += 1
        
        confidences.append(confidence)
        total += 1
    
    accuracy = correct / total * 100
    avg_confidence = np.mean(confidences)
    
    print(f"\n Accuracy: {accuracy:.2f}% ({correct}/{total})")
    print(f" Average Confidence: {avg_confidence:.2%}")
    print(f" Min Confidence: {min(confidences):.2%}")
    print(f" Max Confidence: {max(confidences):.2%}")
    
    if accuracy < 95:
        print(f"  WARNING: Accuracy {accuracy:.2f}% is below 95%!")
    else:
        print(f" PASS: Accuracy is good!")
    
    return accuracy, avg_confidence


def test_per_class_accuracy(inference, samples_per_class=10):
    """Test accuracy per class to find weak classes"""
    print("\n" + "="*70)
    print(" TEST 2: Per-Class Accuracy (Find Weak Classes)")
    print("="*70)
    
    test_data_dir = Path('data/Ranjana 64/3 Testing')
    class_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    
    for class_dir in sorted(test_data_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        
        class_id = int(class_dir.name) - 1  # Folders are 1-62, model expects 0-61
        images = list(class_dir.glob('*.png'))[:samples_per_class]
        
        for img_path in images:
            top_classes, top_probs = inference.classify(str(img_path))
            pred = top_classes[0]
            
            class_stats[class_id]['total'] += 1
            if pred == class_id:
                class_stats[class_id]['correct'] += 1
    
    # Analyze results
    weak_classes = []
    for class_id in sorted(class_stats.keys()):
        stats = class_stats[class_id]
        acc = stats['correct'] / stats['total'] * 100
        
        if acc < 90:
            weak_classes.append((class_id, acc))
    
    print(f"\nTested {len(class_stats)} classes")
    
    if weak_classes:
        print(f"\n  Found {len(weak_classes)} weak classes (<90% accuracy):")
        for class_id, acc in sorted(weak_classes, key=lambda x: x[1])[:10]:
            stats = class_stats[class_id]
            print(f"   Class {class_id}: {acc:.1f}% ({stats['correct']}/{stats['total']})")
    else:
        print(f" All classes have >90% accuracy!")
    
    return weak_classes


def test_similarity_discrimination(inference, num_pairs=50):
    """Test if similarity can actually distinguish similar vs dissimilar"""
    print("\n" + "="*70)
    print(" TEST 3: Similarity Discrimination Power")
    print("="*70)
    
    test_data_dir = Path('data/Ranjana 64/3 Testing')
    
    similar_distances = []
    dissimilar_distances = []
    
    # Get random classes
    class_dirs = [d for d in test_data_dir.iterdir() if d.is_dir()]
    
    print(f"Testing {num_pairs} similar pairs and {num_pairs} dissimilar pairs...")
    
    # Test similar pairs (same class)
    for _ in tqdm(range(num_pairs), desc="Similar pairs"):
        class_dir = random.choice(class_dirs)
        images = list(class_dir.glob('*.png'))
        if len(images) >= 2:
            img1, img2 = random.sample(images, 2)
            similarity, distance = inference.compute_similarity(str(img1), str(img2))
            similar_distances.append(distance)
    
    # Test dissimilar pairs (different classes)
    for _ in tqdm(range(num_pairs), desc="Dissimilar pairs"):
        class1, class2 = random.sample(class_dirs, 2)
        img1 = random.choice(list(class1.glob('*.png')))
        img2 = random.choice(list(class2.glob('*.png')))
        similarity, distance = inference.compute_similarity(str(img1), str(img2))
        dissimilar_distances.append(distance)
    
    # Analyze
    similar_mean = np.mean(similar_distances)
    dissimilar_mean = np.mean(dissimilar_distances)
    threshold = 0.45
    
    # Count errors
    false_negatives = sum(1 for d in similar_distances if d >= threshold)
    false_positives = sum(1 for d in dissimilar_distances if d < threshold)
    
    print(f"\n Results:")
    print(f"Similar pairs distance: {similar_mean:.4f} ± {np.std(similar_distances):.4f}")
    print(f"Dissimilar pairs distance: {dissimilar_mean:.4f} ± {np.std(dissimilar_distances):.4f}")
    print(f"Separation gap: {dissimilar_mean - similar_mean:.4f}")
    print(f"\n False Negatives (similar marked as different): {false_negatives}/{num_pairs} ({false_negatives/num_pairs*100:.1f}%)")
    print(f" False Positives (different marked as similar): {false_positives}/{num_pairs} ({false_positives/num_pairs*100:.1f}%)")
    
    total_errors = false_negatives + false_positives
    accuracy = (2*num_pairs - total_errors) / (2*num_pairs) * 100
    print(f"\n Overall Similarity Accuracy: {accuracy:.2f}%")
    
    if accuracy < 85:
        print(f"  WARNING: Similarity accuracy {accuracy:.2f}% is too low!")
    else:
        print(f" PASS: Similarity discrimination is good!")
    
    return accuracy


def test_confidence_calibration(inference, num_samples=100):
    """Test if confidence scores are actually meaningful"""
    print("\n" + "="*70)
    print(" TEST 4: Confidence Score Calibration")
    print("="*70)
    
    _, _, test_loader = get_data_loaders(batch_size=1, num_workers=0)
    
    # Buckets: 0-50%, 50-70%, 70-90%, 90-95%, 95-99%, 99-100%
    buckets = {
        '0-50%': {'correct': 0, 'total': 0},
        '50-70%': {'correct': 0, 'total': 0},
        '70-90%': {'correct': 0, 'total': 0},
        '90-95%': {'correct': 0, 'total': 0},
        '95-99%': {'correct': 0, 'total': 0},
        '99-100%': {'correct': 0, 'total': 0},
    }
    
    count = 0
    for images, labels in test_loader:
        if count >= num_samples:
            break
        
        true_label = labels[0].item()
        
        # Run inference directly on tensor
        with torch.no_grad():
            outputs = inference.model(images.to(inference.device))
            probs = torch.nn.functional.softmax(outputs, dim=1)
            pred = outputs.argmax(dim=1).item()
            conf = probs[0, pred].item() * 100
        
        # Determine bucket
        if conf < 50:
            bucket = '0-50%'
        elif conf < 70:
            bucket = '50-70%'
        elif conf < 90:
            bucket = '70-90%'
        elif conf < 95:
            bucket = '90-95%'
        elif conf < 99:
            bucket = '95-99%'
        else:
            bucket = '99-100%'
        
        buckets[bucket]['total'] += 1
        if pred == true_label:
            buckets[bucket]['correct'] += 1
        
        count += 1
    
    print(f"\nConfidence vs Actual Accuracy:")
    print(f"{'Confidence':<15} {'Samples':<10} {'Actual Acc':<15} {'Expected':<15}")
    print("-" * 60)
    
    for bucket_name in ['0-50%', '50-70%', '70-90%', '90-95%', '95-99%', '99-100%']:
        b = buckets[bucket_name]
        if b['total'] > 0:
            actual_acc = b['correct'] / b['total'] * 100
            print(f"{bucket_name:<15} {b['total']:<10} {actual_acc:.1f}%{'':<11} {bucket_name}")
        else:
            print(f"{bucket_name:<15} {0:<10} {'N/A':<15} {bucket_name}")
    
    print(f"\n If model is well-calibrated, actual accuracy should match confidence range")


def test_gradcam_sanity(inference, num_samples=5):
    """Test if Grad-CAM actually highlights relevant regions"""
    print("\n" + "="*70)
    print(" TEST 5: Grad-CAM Sanity Check")
    print("="*70)
    
    test_data_dir = Path('data/Ranjana 64/3 Testing')
    
    # Get some test images
    test_images = []
    for class_dir in list(test_data_dir.iterdir())[:5]:
        if class_dir.is_dir():
            images = list(class_dir.glob('*.png'))
            if images:
                test_images.append(str(images[0]))
    
    print(f"Testing Grad-CAM on {len(test_images)} samples...")
    
    all_passed = True
    for img_path in test_images[:num_samples]:
        result = inference.generate_gradcam(img_path)
        
        # Check if CAM has variation (not all zeros or all ones)
        cam = result['cam']
        cam_std = np.std(cam)
        cam_min = np.min(cam)
        cam_max = np.max(cam)
        
        print(f"\n{Path(img_path).parent.name}/{Path(img_path).name}:")
        print(f"  CAM range: [{cam_min:.3f}, {cam_max:.3f}]")
        print(f"  CAM std: {cam_std:.3f}")
        
        if cam_std < 0.01:
            print(f"    WARNING: CAM has very low variation (might be broken)")
            all_passed = False
        else:
            print(f"   CAM looks good")
    
    if all_passed:
        print(f"\n PASS: All Grad-CAMs show variation")
    else:
        print(f"\n  WARNING: Some Grad-CAMs might be broken")
    
    return all_passed


def main():
    print("="*70)
    print(" STRESS TEST: Real-World Validation")
    print("   Testing if the model actually works or is just BS")
    print("="*70)
    
    # Initialize
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint_path = 'models/20251019_1436_efficientnet_b0_seed42/efficientnet_b0_best.pth'
    
    print(f"\nInitializing on {device}...")
    inference = RanjanaInference('efficientnet_b0', device=device, checkpoint_path=checkpoint_path)
    
    # Run tests
    results = {}
    
    # Test 1: Random accuracy
    results['random_acc'], results['avg_conf'] = test_random_samples(inference, num_samples=100)
    
    # Test 2: Per-class accuracy
    results['weak_classes'] = test_per_class_accuracy(inference, samples_per_class=10)
    
    # Test 3: Similarity discrimination
    results['similarity_acc'] = test_similarity_discrimination(inference, num_pairs=50)
    
    # Test 4: Confidence calibration
    test_confidence_calibration(inference, num_samples=100)
    
    # Test 5: Grad-CAM sanity
    results['gradcam_ok'] = test_gradcam_sanity(inference, num_samples=5)
    
    # Final verdict
    print("\n" + "="*70)
    print(" FINAL VERDICT")
    print("="*70)
    
    all_passed = True
    
    print(f"\n Classification Accuracy: {results['random_acc']:.2f}%", end="")
    if results['random_acc'] < 95:
        print(f"   BELOW THRESHOLD!")
        all_passed = False
    else:
        print(f"  PASS")
    
    print(f" Similarity Accuracy: {results['similarity_acc']:.2f}%", end="")
    if results['similarity_acc'] < 85:
        print(f"   BELOW THRESHOLD!")
        all_passed = False
    else:
        print(f"  PASS")
    
    print(f" Weak Classes: {len(results['weak_classes'])}", end="")
    if len(results['weak_classes']) > 5:
        print(f"   TOO MANY!")
        all_passed = False
    else:
        print(f"  PASS")
    
    print(f" Grad-CAM Working: {results['gradcam_ok']}", end="")
    if not results['gradcam_ok']:
        print(f"   FAILED!")
        all_passed = False
    else:
        print(f"  PASS")
    
    print("\n" + "="*70)
    if all_passed:
        print(" VERDICT: MODEL IS SOLID! Ready for production! ")
    else:
        print("  VERDICT: MODEL HAS ISSUES! Needs improvement!")
    print("="*70)


if __name__ == "__main__":
    main()
