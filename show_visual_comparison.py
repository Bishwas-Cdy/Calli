#!/usr/bin/env python3
"""
Save preprocessed images side-by-side to see the problem
"""

from PIL import Image, ImageDraw
import numpy as np
from pathlib import Path

def create_comparison():
    # Your Class 3
    your_img = Image.open("HandWritten/New 3.png")
    if your_img.mode == 'RGBA':
        bg = Image.new('RGB', your_img.size, (255, 255, 255))
        bg.paste(your_img, mask=your_img.split()[3])
        your_img = bg.convert('L')
    elif your_img.mode != 'L':
        your_img = your_img.convert('L')
    your_img_resized = your_img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Training Class 3
    train_img = Image.open("data/Ranjana_36_classes/1 Training/3/3 (1).png")
    if train_img.mode == 'RGBA':
        bg = Image.new('RGB', train_img.size, (255, 255, 255))
        bg.paste(train_img, mask=train_img.split()[3])
        train_img = bg.convert('L')
    elif train_img.mode != 'L':
        train_img = train_img.convert('L')
    train_img_resized = train_img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Test Class 3
    test_img = Image.open("data/Ranjana_36_classes/3 Testing/3/3 (1).png")
    if test_img.mode == 'RGBA':
        bg = Image.new('RGB', test_img.size, (255, 255, 255))
        bg.paste(test_img, mask=test_img.split()[3])
        test_img = bg.convert('L')
    elif test_img.mode != 'L':
        test_img = test_img.convert('L')
    test_img_resized = test_img.resize((64, 64), Image.Resampling.LANCZOS)
    
    # Create comparison image (upscale for visibility)
    scale = 4
    width = 64 * scale * 3 + 40
    height = 64 * scale + 60
    comparison = Image.new('RGB', (width, height), 'white')
    
    # Upscale images for better visibility
    your_upscaled = your_img_resized.resize((64*scale, 64*scale), Image.Resampling.NEAREST)
    train_upscaled = train_img_resized.resize((64*scale, 64*scale), Image.Resampling.NEAREST)
    test_upscaled = test_img_resized.resize((64*scale, 64*scale), Image.Resampling.NEAREST)
    
    # Paste images
    comparison.paste(your_upscaled, (10, 50))
    comparison.paste(train_upscaled, (64*scale + 20, 50))
    comparison.paste(test_upscaled, (64*scale*2 + 30, 50))
    
    # Add labels
    draw = ImageDraw.Draw(comparison)
    draw.text((10, 10), "Your Class 3", fill='black')
    draw.text((10, 25), f"Mean: {np.array(your_img_resized).mean():.1f}", fill='red')
    
    draw.text((64*scale + 20, 10), "Training Class 3", fill='black')
    draw.text((64*scale + 20, 25), f"Mean: {np.array(train_img_resized).mean():.1f}", fill='green')
    
    draw.text((64*scale*2 + 30, 10), "Test Class 3", fill='black')
    draw.text((64*scale*2 + 30, 25), f"Mean: {np.array(test_img_resized).mean():.1f}", fill='green')
    
    comparison.save('HandWritten/VISUAL_COMPARISON.png')
    print("✓ Saved: HandWritten/VISUAL_COMPARISON.png")
    print("\nOpen this image to see the difference!")
    print(f"Your image mean: {np.array(your_img_resized).mean():.1f}")
    print(f"Training mean: {np.array(train_img_resized).mean():.1f}")
    print(f"Test mean: {np.array(test_img_resized).mean():.1f}")

if __name__ == "__main__":
    create_comparison()
