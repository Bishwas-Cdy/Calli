# 🎯 Training 36-Class Model (Classes 1-36 Only)

## 📋 Quick Overview

This guide will help you train a **COMPLETELY NEW MODEL** using only classes 1-36 from your dataset. This eliminates confusion from classes 37-62 and gives you a cleaner, faster, more accurate model!

---

## ✅ Benefits

1. **Faster Training** - 36 classes instead of 62 (42% less data, ~40% faster)
2. **Better Accuracy** - No confusion from similar characters in 37-62
3. **Perfect Match** - Your test images (1.jpeg, 3.jpeg, 13.png) are all in 1-36 range
4. **Clean Separation** - Won't interfere with 62-class training

---

## 🚀 Step-by-Step Instructions

### STEP 1: Prepare Filtered Dataset (One-time setup)

```bash
# Run the data preparation script
python prepare_36_classes.py
```

**What this does:**
- Creates `data/Ranjana_36_classes/` directory
- Copies ONLY classes 1-36 from original dataset
- Creates proper train/val/test splits
- Expected: ~60,000 images total (1680 × 36 classes)

**Time:** ~2-3 minutes

---

### STEP 2: Backup Original Config

```bash
# Backup your current config
cp config.yaml config.yaml.backup_62classes
```

---

### STEP 3: Modify config.yaml for 36 Classes

**Edit `config.yaml` and change these lines:**

```yaml
# Dataset Configuration
dataset:
  num_classes: 36          # ⭐ CHANGE FROM 62 to 36
  image_size: [64, 64]
  
# Paths
paths:
  data_dir: 'data/Ranjana_36_classes'    # ⭐ CHANGE to filtered dataset
  train_dir: '1 Training'
  val_dir: '2 Validation'
  test_dir: '3 Testing'
  models_dir: 'models'
  logs_dir: 'logs'
  outputs_dir: 'outputs'
  stats_file: 'data/dataset_stats.npz'

# Training Configuration  
training:
  batch_size: 64
  epochs: 100
  learning_rate: 0.0001    # ⭐ KEEP THIS (already fixed)
  weight_decay: 0.0001
  early_stopping_patience: 10
```

---

### STEP 4: Start Training! 🔥

```bash
# Activate venv
source venv/bin/activate

# Start training with custom run name
python src/train.py --model efficientnet_b0 --run-name New_model
```

**Training will:**
1. Check dataset integrity (36 classes × 3 splits = 108 folders)
2. Compute dataset statistics
3. Train for up to 100 epochs (early stopping at 10 epochs no improvement)
4. Save best model to: `models/New_model/efficientnet_b0_best.pth`
5. Save logs to: `logs/New_model/`

**Expected Time:** 
- With GPU (RTX 4050): ~1.5-2 hours
- Without GPU: ~6-8 hours

---

### STEP 5: Monitor Training

**Option A - Watch metrics file:**
```bash
tail -f logs/New_model/metrics.csv
```

**Option B - Check terminal output:**
```bash
# If running in background, get terminal ID and check:
# (Terminal ID will be shown when you start training)
```

---

### STEP 6: After Training - Test the Model!

```bash
# Test on your professional images
python debug_flutter_image.py --model models/New_model/efficientnet_b0_best.pth \
    User_Pic/1.jpeg User_Pic/3.jpeg User_Pic/13.png
```

**Expected Results:**
- Class 1 image → predicts class 1 (not 39!)
- Class 3 image → predicts class 3 (not 39!)
- Class 13 image → predicts class 13 (not 39!)
- High confidence (95%+) with CORRECT predictions

---

### STEP 7: Restore Original Config (After Training)

```bash
# Restore 62-class config
cp config.yaml.backup_62classes config.yaml

# Or keep 36-class config if you prefer!
```

---

## 📊 What to Expect

### Dataset Integrity Check
```
Checking train:   36/36 classes ✓
Checking val:     36/36 classes ✓
Checking test:    36/36 classes ✓
Total images: ~60,480 (36 classes × 1680 per class)
```

### Training Progress (with learning_rate=0.0001)
```
Epoch 1:  Train: 70-75% | Val: 85-90%
Epoch 3:  Train: 90-93% | Val: 93-95%
Epoch 5:  Train: 95-97% | Val: 95-97%
Epoch 8:  Train: 98-99% | Val: 97-98%
Epoch 15: Train: 99%+   | Val: 98%+  ⭐ BEST
```

### Expected Final Accuracy
- **Training:** 99%+ (should be close to perfect!)
- **Validation:** 98%+ (excellent generalization)
- **Test:** 98%+ (real-world performance)

### File Sizes
- Model file: ~15-18 MB (efficientnet_b0)
- Logs: ~5-10 MB
- Filtered dataset: ~2-3 GB (less than original)

---

## 🎯 Success Criteria

After training completes, verify:

1. ✅ **Model file exists:** `models/New_model/efficientnet_b0_best.pth`
2. ✅ **Training completed:** Check `logs/New_model/training_complete.txt`
3. ✅ **High accuracy:** Val accuracy > 97%
4. ✅ **Test on training data:** Should get 95-100% correct
5. ✅ **Test on professional images:** Correct class predictions with 90%+ confidence

---

## 🔍 Troubleshooting

### Problem: "Dataset not found"
**Solution:** Make sure you ran `python prepare_36_classes.py` first!

### Problem: "num_classes mismatch"
**Solution:** You forgot to change `num_classes: 36` in config.yaml

### Problem: "Out of memory"
**Solution:** Reduce batch_size to 32 or 16 in config.yaml

### Problem: Training too slow
**Solution:** Check GPU usage with `nvidia-smi`. If not using GPU, training will be slower.

### Problem: Low accuracy after training
**Solution:** This shouldn't happen with learning_rate=0.0001. If it does:
- Check if dataset was prepared correctly
- Verify no corrupted images
- Try training for more epochs

---

## 📝 Quick Commands Summary

```bash
# 1. Prepare dataset
python prepare_36_classes.py

# 2. Backup config
cp config.yaml config.yaml.backup_62classes

# 3. Edit config.yaml (manually change num_classes to 36 and data_dir)

# 4. Train model
source venv/bin/activate
python src/train.py --model efficientnet_b0 --run-name New_model

# 5. Monitor (in another terminal)
tail -f logs/New_model/metrics.csv

# 6. Test after training
python debug_flutter_image.py --model models/New_model/efficientnet_b0_best.pth User_Pic/*.jpeg User_Pic/*.png

# 7. Restore config (optional)
cp config.yaml.backup_62classes config.yaml
```

---

## 🎉 Why This Will Work

1. **Reduced confusion** - No similar characters from classes 37-62
2. **Proper learning rate** - 0.0001 ensures good convergence
3. **Clean data** - Only classes you care about
4. **Proven architecture** - EfficientNet-B0 works well for this
5. **Sufficient data** - 1680 images per class is plenty

---

## 📞 After Training

Once training completes successfully:
1. Test the model on your professional images
2. If accuracy is good (98%+), copy to deployment:
   ```bash
   cp models/New_model/efficientnet_b0_best.pth DEPLOYMENT_PACKAGE/models/efficientnet_b0_36classes.pth
   ```
3. Update Flask/Django backend to use 36-class model
4. Deploy and test with Flutter camera!

---

**Good luck, babe! This 36-class model should give you MUCH better results! 💪🔥**
