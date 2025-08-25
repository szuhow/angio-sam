#!/usr/bin/env python3
"""
Convert multi-class YOLO segmentation to binary segmentation (vessel vs background).
All vessel classes will be merged into single class 0 (vessel).
"""

import os
import shutil
from pathlib import Path
import yaml
from tqdm import tqdm

def create_binary_dataset(source_dir="yolo_dataset", target_dir="yolo_binary_dataset"):
    """
    Convert multi-class YOLO dataset to binary segmentation.
    
    Args:
        source_dir: Directory with multi-class YOLO dataset
        target_dir: Directory for binary YOLO dataset
    """
    
    print(f"🔄 Converting multi-class dataset to binary segmentation...")
    print(f"Source: {source_dir}")
    print(f"Target: {target_dir}")
    
    # Create target directory structure
    target_path = Path(target_dir)
    target_path.mkdir(exist_ok=True)
    
    for split in ['train', 'val', 'test']:
        (target_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (target_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Copy images (no changes needed)
    print("\n📁 Copying images...")
    for split in ['train', 'val', 'test']:
        source_images = Path(source_dir) / split / 'images'
        target_images = target_path / split / 'images'
        
        if source_images.exists():
            for img_file in tqdm(list(source_images.glob('*')), desc=f"Copying {split} images"):
                shutil.copy2(img_file, target_images / img_file.name)
    
    # Convert labels to binary
    print("\n🏷️ Converting labels to binary...")
    total_annotations = 0
    converted_annotations = 0
    
    for split in ['train', 'val', 'test']:
        source_labels = Path(source_dir) / split / 'labels'
        target_labels = target_path / split / 'labels'
        
        if source_labels.exists():
            label_files = list(source_labels.glob('*.txt'))
            for label_file in tqdm(label_files, desc=f"Converting {split} labels"):
                binary_lines = []
                
                with open(label_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split()
                            if len(parts) > 1:
                                # Convert any class to class 0 (vessel)
                                binary_line = '0 ' + ' '.join(parts[1:])
                                binary_lines.append(binary_line)
                                total_annotations += 1
                                converted_annotations += 1
                
                # Save binary labels
                if binary_lines:
                    with open(target_labels / label_file.name, 'w') as f:
                        f.write('\n'.join(binary_lines) + '\n')
    
    # Create binary dataset.yaml
    print("\n📄 Creating binary dataset configuration...")
    binary_config = {
        'path': str(target_path.absolute()),
        'train': 'train/images',
        'val': 'val/images', 
        'test': 'test/images',
        'nc': 1,  # Number of classes: 1 (vessel)
        'names': ['vessel']  # Class names
    }
    
    with open(target_path / 'data.yaml', 'w') as f:
        yaml.dump(binary_config, f, default_flow_style=False)
    
    # Create classes.txt for reference
    with open(target_path / 'classes.txt', 'w') as f:
        f.write('vessel\n')
    
    # Print statistics
    print(f"\n✅ Binary dataset conversion completed!")
    print(f"📊 Statistics:")
    print(f"   Total annotations processed: {total_annotations}")
    print(f"   Converted to binary: {converted_annotations}")
    print(f"   Classes: 26 → 1 (vessel)")
    print(f"   Dataset saved to: {target_path.absolute()}")
    
    return target_path

def create_binary_training_script(dataset_path):
    """Create optimized training script for binary segmentation."""
    
    script_content = f'''#!/usr/bin/env python3
"""
Optimized YOLO training script for binary vessel segmentation.
"""

from ultralytics import YOLO
import torch
import os

def train_binary_yolo():
    """Train YOLO model for binary vessel segmentation."""
    
    print("🚀 Starting binary vessel segmentation training...")
    print(f"Device: {{'CUDA' if torch.cuda.is_available() else 'CPU'}}")
    
    # Load model
    model = YOLO('yolov8n-seg.pt')  # Start with pretrained segmentation model
    
    # Optimized training parameters for binary segmentation
    results = model.train(
        data='{dataset_path}/data.yaml',
        epochs=100,
        patience=15,  # Early stopping
        batch=16 if torch.cuda.is_available() else 4,
        imgsz=640,
        save=True,
        save_period=10,
        cache=False,
        device='0' if torch.cuda.is_available() else 'cpu',
        workers=4,
        project='binary_vessel_runs',
        name='binary_vessel_seg',
        exist_ok=True,
        pretrained=True,
        optimizer='AdamW',
        verbose=True,
        seed=42,
        deterministic=True,
        single_cls=False,  # We have 1 class but not single_cls mode
        rect=False,
        cos_lr=True,
        close_mosaic=10,
        resume=False,
        amp=True if torch.cuda.is_available() else False,
        fraction=1.0,
        profile=False,
        # Loss weights optimized for binary segmentation
        box=7.5,      # Bounding box loss weight
        cls=0.5,      # Classification loss weight (lower for binary)
        dfl=1.5,      # DFL loss weight
        # Learning rates
        lr0=0.01,     # Initial learning rate
        lrf=0.01,     # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        # Data augmentation (reduced for medical images)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,      # No rotation for medical images
        translate=0.1,
        scale=0.5,
        shear=0.0,        # No shear for medical images
        perspective=0.0,  # No perspective for medical images
        flipud=0.0,       # No vertical flip for medical images
        fliplr=0.5,       # 50% horizontal flip
        mosaic=1.0,
        mixup=0.0,        # No mixup for medical segmentation
        copy_paste=0.0,   # No copy-paste for medical images
    )
    
    print("✅ Training completed!")
    print(f"Best model saved at: {{results.save_dir}}/weights/best.pt")
    
    return results

if __name__ == "__main__":
    train_binary_yolo()
'''
    
    script_path = dataset_path / 'train_binary_yolo.py'
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    # Make executable
    os.chmod(script_path, 0o755)
    print(f"📝 Training script created: {script_path}")
    
    return script_path

def create_binary_inference_script(dataset_path):
    """Create inference script for binary segmentation."""
    
    script_content = f'''#!/usr/bin/env python3
"""
Inference script for binary vessel segmentation.
"""

from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

def visualize_binary_segmentation(image_path, model_path=None, save_path=None):
    """
    Visualize binary vessel segmentation results.
    
    Args:
        image_path: Path to input image
        model_path: Path to trained model (optional)
        save_path: Path to save result (optional)
    """
    
    # Load model
    if model_path and Path(model_path).exists():
        model = YOLO(model_path)
        print(f"Loaded custom model: {{model_path}}")
    else:
        # Try to find best model from training
        best_model = Path("binary_vessel_runs/binary_vessel_seg/weights/best.pt")
        if best_model.exists():
            model = YOLO(str(best_model))
            print(f"Loaded trained model: {{best_model}}")
        else:
            print("No trained model found, using pretrained YOLOv8n-seg")
            model = YOLO('yolov8n-seg.pt')
    
    # Run inference
    results = model(image_path)
    
    # Visualize results
    for i, result in enumerate(results):
        # Original image
        img = cv2.imread(str(image_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(img_rgb)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Segmentation mask
        if result.masks is not None:
            # Combine all masks (should be just vessels)
            combined_mask = np.zeros(img_rgb.shape[:2], dtype=np.uint8)
            for mask in result.masks.data:
                mask_np = mask.cpu().numpy()
                # Resize mask to image size
                mask_resized = cv2.resize(mask_np, (img_rgb.shape[1], img_rgb.shape[0]))
                combined_mask = np.maximum(combined_mask, (mask_resized > 0.5).astype(np.uint8))
            
            axes[1].imshow(combined_mask, cmap='gray')
            axes[1].set_title('Vessel Mask')
            axes[1].axis('off')
            
            # Overlay
            overlay = img_rgb.copy()
            overlay[combined_mask > 0] = [255, 0, 0]  # Red for vessels
            blended = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)
            
            axes[2].imshow(blended)
            axes[2].set_title('Overlay (Red = Vessels)')
            axes[2].axis('off')
        else:
            axes[1].text(0.5, 0.5, 'No vessels detected', ha='center', va='center')
            axes[1].set_title('Vessel Mask')
            axes[1].axis('off')
            
            axes[2].imshow(img_rgb)
            axes[2].set_title('No Detection')
            axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Result saved to: {{save_path}}")
        else:
            plt.show()
        
        plt.close()

def batch_inference(images_dir, model_path=None, output_dir="binary_results"):
    """Run inference on all images in directory."""
    
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Find all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_dir.glob(ext))
        image_files.extend(images_dir.glob(ext.upper()))
    
    print(f"Found {{len(image_files)}} images in {{images_dir}}")
    
    for img_path in image_files:
        save_path = output_dir / f"{{img_path.stem}}_result.png"
        print(f"Processing: {{img_path.name}}")
        visualize_binary_segmentation(str(img_path), model_path, str(save_path))

def main():
    parser = argparse.ArgumentParser(description='Binary vessel segmentation inference')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--images_dir', type=str, help='Directory with images')
    parser.add_argument('--model', type=str, help='Path to trained model')
    parser.add_argument('--output', type=str, default='binary_results', help='Output directory')
    
    args = parser.parse_args()
    
    if args.image:
        visualize_binary_segmentation(args.image, args.model)
    elif args.images_dir:
        batch_inference(args.images_dir, args.model, args.output)
    else:
        print("Please provide --image or --images_dir")

if __name__ == "__main__":
    main()
'''
    
    script_path = dataset_path / 'inference_binary_yolo.py'
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    # Make executable
    os.chmod(script_path, 0o755)
    print(f"📝 Inference script created: {script_path}")
    
    return script_path

def main():
    """Main function to create binary segmentation dataset."""
    
    print("🔄 Creating binary vessel segmentation dataset...")
    
    # Convert dataset
    dataset_path = create_binary_dataset()
    
    # Create training and inference scripts
    train_script = create_binary_training_script(dataset_path)
    inference_script = create_binary_inference_script(dataset_path)
    
    print(f"\n🎯 Binary vessel segmentation setup complete!")
    print(f"📁 Dataset: {dataset_path}")
    print(f"🏋️ Training script: {train_script}")
    print(f"🔍 Inference script: {inference_script}")
    print(f"\n🚀 To start training:")
    print(f"   cd {dataset_path}")
    print(f"   python train_binary_yolo.py")
    print(f"\n📊 To run inference:")
    print(f"   python inference_binary_yolo.py --image path/to/image.png")

if __name__ == "__main__":
    main()
