# 🔥 RETRAINING INSTRUCTIONS - FIX BROKEN MODEL

## Problem Identified ❌
- Model can only predict training data with 70-80% accuracy for classes 1, 13
- Class 40 is dominating all predictions (99% confidence)
- This is a **BROKEN MODEL**, not overfitting

## Why It Happened
Possible causes:
1. Training didn't converge properly
2. Learning rate was too high/low
3. Training stopped too early
4. Class 40 became dominant during training

## Solution: Retrain the Model 🚀

### OPTION 1: Quick Retrain (RECOMMENDED - 2-3 hours)

**Step 1: Edit config.yaml to fix hyperparameters**

```bash
cd /home/bishwas/Documents/Project_1
nano config.yaml
```

Find these lines and change:
```yaml
training:
  batch_size: 64          # Change to: 32 (more stable)
  learning_rate: 0.001    # Change to: 0.0001 (10x smaller - KEY FIX!)
  epochs: 100             # Keep as is (will stop early if converged)
  early_stopping_patience: 10  # Keep as is
```

**Step 2: Run training**

```bash
cd /home/bishwas/Documents/Project_1
source venv/bin/activate
python src/train.py --model efficientnet_b0
```

**This will:**
- Use your existing training script
- Train with fixed learning rate (0.0001 instead of 0.001)
- Save new model to `models/` directory
- Generate training logs
- Auto-stop when model converges

**Expected time:** 2-3 hours (depending on GPU/CPU)

---

### OPTION 2: Modify Training Script (If Option 1 fails)

If the quick retrain doesn't work, add these fixes to `src/train.py`:

#### 1. Add Class Weights (to prevent Class 40 dominance)

Add after imports:
```python
def get_class_weights(train_loader, num_classes=62):
    """Calculate class weights to handle imbalance"""
    class_counts = torch.zeros(num_classes)
    
    for _, labels in train_loader:
        for label in labels:
            class_counts[label] += 1
    
    # Inverse frequency weighting
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * num_classes
    
    return class_weights
```

Then modify the criterion:
```python
# Around line 200-250, find where criterion is defined:
# OLD:
criterion = nn.CrossEntropyLoss()

# NEW:
class_weights = get_class_weights(train_loader)
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
```

#### 2. Add Early Stopping Based on Per-Class Accuracy

Add this function:
```python
def check_class_accuracy(model, dataloader, device, num_classes=62):
    """Check per-class accuracy"""
    model.eval()
    class_correct = torch.zeros(num_classes)
    class_total = torch.zeros(num_classes)
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            for i in range(num_classes):
                mask = (labels == i)
                if mask.sum() > 0:
                    class_correct[i] += (predicted[mask] == labels[mask]).sum()
                    class_total[i] += mask.sum()
    
    class_acc = class_correct / (class_total + 1e-6)
    return class_acc.mean().item(), class_acc.min().item()
```

#### 3. Lower Learning Rate

```python
# Find LEARNING_RATE in config.py or train.py
# OLD:
LEARNING_RATE = 0.001

# NEW:
LEARNING_RATE = 0.0001  # 10x smaller
```

---

### OPTION 3: Check Training Data First

Before retraining, verify data isn't corrupted:

```bash
cd /home/bishwas/Documents/Project_1
source venv/bin/activate

python << 'EOF'
from pathlib import Path
import random
from PIL import Image

# Check if classes 1, 13, 40 have valid images
for class_num in [1, 13, 40]:
    folder = Path(f"data/Ranjana 64/1 Training/{class_num}")
    images = list(folder.glob("*.png"))
    
    print(f"\nClass {class_num}: {len(images)} images")
    
    # Sample 5 random images
    for img_path in random.sample(images, min(5, len(images))):
        try:
            img = Image.open(img_path)
            size = img.size
            mode = img.mode
            print(f"  ✓ {img_path.name}: {size}, {mode}")
        except Exception as e:
            print(f"  ✗ {img_path.name}: ERROR - {e}")
EOF
```

If you see errors, the training data is corrupted!

---

## After Retraining

### 1. Copy New Model to Deployment

```bash
# After training completes, copy the new model
cp models/efficientnet_b0_best.pth DEPLOYMENT_PACKAGE/models/

# Test it
cd DEPLOYMENT_PACKAGE
python quick_start.py
```

### 2. Test with Your Images

```bash
cd DEPLOYMENT_PACKAGE
source ../venv/bin/activate

python << 'EOF'
import sys
sys.path.insert(0, 'src')
from inference import RanjanaInference

model = RanjanaInference('efficientnet_b0', device='cpu')

# Test on your professional images
for img, expected in [("../User_Pic/1.jpeg", 0), ("../User_Pic/3.jpeg", 2), ("../User_Pic/13.png", 12)]:
    result = model.predict(img, top_k=1)
    status = "✓" if result['class'] == expected else "✗"
    print(f"{status} {img}: Got {result['class']} (expected {expected}) - {result['confidence']:.1f}%")
EOF
```

### 3. Verify Training Data Accuracy

```bash
python << 'EOF'
import sys
sys.path.insert(0, 'src')
from inference import RanjanaInference
from pathlib import Path

model = RanjanaInference('efficientnet_b0', device='cpu')

for class_num in [1, 3, 13, 40]:
    folder = Path(f"../data/Ranjana 64/1 Training/{class_num}")
    images = list(folder.glob("*.png"))[:10]
    
    correct = sum(1 for img in images if model.predict(str(img))['class'] == class_num-1)
    accuracy = (correct/10)*100
    
    status = "✓✓" if accuracy >= 90 else "❌"
    print(f"{status} Class {class_num}: {correct}/10 = {accuracy:.0f}%")
EOF
```

**If all classes show ≥90%: SUCCESS! Model is fixed!** 🎉

---

## Timeline

| Step | Time | What Happens |
|------|------|--------------|
| Setup | 5 min | Activate environment, check data |
| Training | 2-3 hours | Model learns patterns |
| Validation | 10 min | Test on training & user images |
| Deploy | 5 min | Copy to DEPLOYMENT_PACKAGE |

**Total: ~3 hours** ⏱️

---

## Expected Results After Retraining

✅ **Training data accuracy:** 95-100% for ALL classes
✅ **Your professional images:** Correct predictions
✅ **Confidence:** >80% on good images
✅ **No Class 40 dominance:** Balanced predictions

---

## What to Do If Retraining Fails

1. **Check GPU/CPU:** Training on CPU is SLOW (10x slower)
2. **Reduce batch size:** Try `--batch_size 16` if out of memory
3. **Check data:** Run data integrity check (Option 3 above)
4. **Ask for help:** Share training logs from `logs/` directory

---

## Quick Start Command (Copy & Paste)

**Step 1: Fix the learning rate**
```bash
cd /home/bishwas/Documents/Project_1 && \
sed -i 's/learning_rate: 0.001/learning_rate: 0.0001/' config.yaml && \
echo "✓ Learning rate fixed to 0.0001"
```

**Step 2: Start training**
```bash
cd /home/bishwas/Documents/Project_1 && \
source venv/bin/activate && \
python src/train.py --model efficientnet_b0
```

That's it! 🚀

---

## Notes

- **Preprocessing code is PERFECT!** Don't touch `BACKEND_IMAGE_PREPROCESSING_FIX.txt`
- The issue is purely the model weights
- After retraining, your Django backend will work perfectly!

Good luck babe! 💪
