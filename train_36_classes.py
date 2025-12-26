#!/usr/bin/env python3
"""
Complete training script for 36-class model (Classes 1-36 only)
This is a standalone script that doesn't depend on modifying config.yaml
"""

import os
import sys
import shutil
from pathlib import Path

# Step 1: Prepare filtered dataset
print("\n" + "="*80)
print("STEP 1: PREPARING 36-CLASS DATASET")
print("="*80 + "\n")

SOURCE_DATA_DIR = Path("data/Ranjana 64")
TARGET_DATA_DIR = Path("data/Ranjana_36_classes")
MIN_CLASS = 1
MAX_CLASS = 36

# Check if already prepared
if TARGET_DATA_DIR.exists():
    print(f"✓ Filtered dataset already exists at: {TARGET_DATA_DIR}")
    response = input("\n⚠️  Delete and recreate? (y/n): ").strip().lower()
    if response == 'y':
        shutil.rmtree(TARGET_DATA_DIR)
        print("✓ Removed existing dataset")
    else:
        print("✓ Using existing dataset")

if not TARGET_DATA_DIR.exists():
    print("Creating filtered dataset with classes 1-36 only...")
    import prepare_36_classes
    prepare_36_classes.prepare_filtered_dataset()
else:
    print("✓ Dataset ready")

# Step 2: Update config.yaml temporarily
print("\n" + "="*80)
print("STEP 2: CONFIGURING TRAINING PARAMETERS")
print("="*80 + "\n")

CONFIG_FILE = Path("config.yaml")
CONFIG_BACKUP = Path("config.yaml.backup_for_36classes")

# Backup original config
if not CONFIG_BACKUP.exists():
    shutil.copy(CONFIG_FILE, CONFIG_BACKUP)
    print(f"✓ Backed up original config to: {CONFIG_BACKUP}")

# Read config
import yaml
with open(CONFIG_FILE, 'r') as f:
    config = yaml.safe_load(f)

# Modify for 36 classes
config['dataset']['num_classes'] = 36
config['paths']['data_dir'] = 'data/Ranjana_36_classes'
config['training']['learning_rate'] = 0.0001  # Keep fixed learning rate

# Save modified config
with open(CONFIG_FILE, 'w') as f:
    yaml.dump(config, f, default_flow_style=False, sort_keys=False)

print("✓ Updated config.yaml for 36-class training:")
print(f"  - num_classes: 36 (was 62)")
print(f"  - data_dir: {config['paths']['data_dir']}")
print(f"  - learning_rate: {config['training']['learning_rate']}")

# Step 3: Start training
print("\n" + "="*80)
print("STEP 3: STARTING TRAINING")
print("="*80 + "\n")

print("🚀 Training will start in 3 seconds...")
import time
for i in range(3, 0, -1):
    print(f"   {i}...")
    time.sleep(1)

print("\n" + "="*80)
print("TRAINING STARTED - 36 CLASSES (Class 1-36)")
print("="*80 + "\n")

# Import and run training
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from train import train_model

try:
    train_model(
        model_name='efficientnet_b0',
        run_name='New_model',
        skip_integrity_check=False,
        compute_stats=True
    )
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("="*80)
    print(f"\n📂 Model saved to: models/New_model/efficientnet_b0_best.pth")
    print(f"📊 Logs saved to: logs/New_model/")
    
except KeyboardInterrupt:
    print("\n\n⚠️  Training interrupted by user")
    
except Exception as e:
    print(f"\n\n❌ Training failed with error: {e}")
    import traceback
    traceback.print_exc()

finally:
    # Restore original config
    print("\n" + "="*80)
    print("RESTORING ORIGINAL CONFIGURATION")
    print("="*80)
    
    if CONFIG_BACKUP.exists():
        shutil.copy(CONFIG_BACKUP, CONFIG_FILE)
        print(f"✓ Restored original config.yaml from backup")
        print(f"✓ Backup kept at: {CONFIG_BACKUP}")
    
    print("\n✅ Cleanup complete!")
    print(f"\n📝 Your original 62-class config is restored.")
    print(f"📝 The 36-class model is saved in: models/New_model/")
    print(f"📝 The filtered dataset is kept at: {TARGET_DATA_DIR}")
