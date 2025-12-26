#!/usr/bin/env python3
"""
Preprocess reference images for Ranjana character recognition
Converts all images to: WHITE character on BLACK background, 64x64, grayscale

Usage:
    python prepare_references.py input_folder output_folder
    
Example:
    python prepare_references.py raw_references/ processed_references/
"""

import sys
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path


def preprocess_reference_image(img_path, output_path):
    """
    Preprocess a single reference image to match training data format:
    WHITE character on BLACK background
    """
    try:
        # Load image
        img = Image.open(img_path)
        original_mode = img.mode
        original_size = img.size
        
        # Convert RGBA → RGB with black background
        if img.mode == 'RGBA':
            background = Image.new('RGB', img.size, (0, 0, 0))  # Black background
            background.paste(img, mask=img.split()[3])
            img = background
        
        # Convert to grayscale
        img = img.convert('L')
        
        # Check background color by sampling corners AND center edges
        arr = np.array(img)
        
        # Sample multiple points around the edges
        h, w = arr.shape
        edge_samples = [
            arr[0, 0], arr[0, w//2], arr[0, -1],           # Top edge
            arr[h//2, 0], arr[h//2, -1],                    # Middle edges
            arr[-1, 0], arr[-1, w//2], arr[-1, -1]          # Bottom edge
        ]
        edges_avg = np.mean(edge_samples)
        
        # Also check if the overall image is darker than it should be
        mean_brightness = arr.mean()
        
        # If edges are NOT black (> 30) OR if mean brightness suggests white bg, invert
        inverted = False
        if edges_avg > 30 or mean_brightness > 127:
            img = ImageOps.invert(img)
            inverted = True
            arr = np.array(img)  # Update array after inversion
            mean_brightness = arr.mean()
        
        corners_avg = edges_avg
        
        # Resize to 64x64
        img = img.resize((64, 64), Image.Resampling.LANCZOS)
        
        # Save as PNG
        img.save(output_path, 'PNG')
        
        # Return stats
        return {
            'success': True,
            'original_mode': original_mode,
            'original_size': original_size,
            'inverted': inverted,
            'original_brightness': mean_brightness,
            'corners_avg': corners_avg
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e)
        }


def main():
    if len(sys.argv) != 3:
        print("Usage: python prepare_references.py input_folder output_folder")
        print("\nExample:")
        print("  python prepare_references.py raw_references/ processed_references/")
        sys.exit(1)
    
    input_folder = Path(sys.argv[1])
    output_folder = Path(sys.argv[2])
    
    # Validate input folder
    if not input_folder.exists():
        print(f"❌ Error: Input folder not found: {input_folder}")
        sys.exit(1)
    
    # Create output folder
    output_folder.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("REFERENCE IMAGE PREPROCESSOR")
    print("="*80)
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print("\nProcessing images to: WHITE character on BLACK background (64x64)")
    print("="*80)
    
    # Find all image files
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_folder.glob(ext))
    
    if not image_files:
        print(f"\n❌ No images found in {input_folder}")
        sys.exit(1)
    
    print(f"\nFound {len(image_files)} images\n")
    
    # Process each image
    success_count = 0
    failed_count = 0
    
    for img_path in sorted(image_files):
        # Create output filename (keep same name, force .png extension)
        output_path = output_folder / f"{img_path.stem}.png"
        
        print(f"Processing: {img_path.name:40s} ", end="")
        
        result = preprocess_reference_image(img_path, output_path)
        
        if result['success']:
            success_count += 1
            status = "✓"
            if result['inverted']:
                status += " (inverted)"
            print(f"{status}")
            print(f"           {result['original_mode']:5s} {result['original_size'][0]}x{result['original_size'][1]:4d} "
                  f"→ L 64x64 | Brightness: {result['original_brightness']:.1f}")
        else:
            failed_count += 1
            print(f"✗ FAILED: {result['error']}")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"✓ Successful: {success_count}")
    print(f"✗ Failed: {failed_count}")
    print(f"Total: {len(image_files)}")
    print(f"\nProcessed images saved to: {output_folder}")
    print("="*80)
    
    if failed_count == 0:
        print("\n🎉 All images processed successfully!")
        print("\nThese reference images are now ready to use with the model.")
        print("They match the training data format: WHITE character on BLACK background")
    else:
        print(f"\n⚠️  {failed_count} images failed to process. Check the errors above.")


if __name__ == "__main__":
    main()
