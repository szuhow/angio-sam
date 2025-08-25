#!/usr/bin/env python3
"""
Prepare dataset and train YOLO model for coronary artery segmentation.
This script sets up the dataset structure and training configuration for YOLOv8 segmentation.
"""

import os
import shutil
import random
import yaml
from pathlib import Path
import argparse


def create_yolo_dataset_structure(images_dir, labels_dir, output_dir, train_split=0.8, val_split=0.1, test_split=0.1):
    """
    Create YOLO dataset structure with train/val/test splits.
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing YOLO label files
        output_dir: Output directory for structured dataset
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        test_split: Fraction of data for testing
    """
    print("Creating YOLO dataset structure...")
    
    # Create directory structure
    dataset_root = Path(output_dir)
    for split in ['train', 'val', 'test']:
        (dataset_root / split / 'images').mkdir(parents=True, exist_ok=True)
        (dataset_root / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = []
    for ext in ['.png', '.jpg', '.jpeg']:
        image_files.extend(Path(images_dir).glob(f'*{ext}'))
    
    print(f"Found {len(image_files)} images")
    
    # Shuffle and split
    random.shuffle(image_files)
    n_total = len(image_files)
    n_train = int(n_total * train_split)
    n_val = int(n_total * val_split)
    
    splits = {
        'train': image_files[:n_train],
        'val': image_files[n_train:n_train + n_val],
        'test': image_files[n_train + n_val:]
    }
    
    print(f"Data splits: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    
    # Copy files to appropriate directories
    for split_name, files in splits.items():
        print(f"Processing {split_name} split...")
        
        for img_path in files:
            img_name = img_path.name
            label_name = img_path.stem + '.txt'
            
            # Copy image
            dst_img = dataset_root / split_name / 'images' / img_name
            shutil.copy2(img_path, dst_img)
            
            # Copy label if exists
            label_path = Path(labels_dir) / label_name
            if label_path.exists():
                dst_label = dataset_root / split_name / 'labels' / label_name
                shutil.copy2(label_path, dst_label)
    
    # Copy classes.txt
    classes_src = Path(labels_dir) / 'classes.txt'
    if classes_src.exists():
        shutil.copy2(classes_src, dataset_root / 'classes.txt')
    
    print(f"Dataset structure created in: {output_dir}")
    return dataset_root


def create_yolo_config(dataset_root, classes_file):
    """
    Create YOLO configuration file (data.yaml).
    
    Args:
        dataset_root: Path to dataset root directory
        classes_file: Path to classes.txt file
    """
    # Load class names
    with open(classes_file, 'r') as f:
        class_names = [line.strip() for line in f.readlines()]
    
    # Create configuration
    config = {
        'path': str(dataset_root.absolute()),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(class_names),  # number of classes
        'names': class_names
    }
    
    # Save configuration
    config_path = dataset_root / 'data.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"YOLO config saved to: {config_path}")
    return config_path


def create_training_script(dataset_root, model_name='yolov8n-seg.pt'):
    """
    Create training script for YOLO model.
    
    Args:
        dataset_root: Path to dataset root directory
        model_name: YOLO model to use for training
    """
    training_script = f"""#!/usr/bin/env python3
\"\"\"
Train YOLO segmentation model for coronary artery detection.
\"\"\"

from ultralytics import YOLO
import torch
import os

def main():
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {{device}}")
    
    # Load model
    model = YOLO('{model_name}')  # Load pretrained model
    
    # Training parameters
    results = model.train(
        data='{dataset_root.absolute()}/data.yaml',
        epochs=100,
        imgsz=512,
        batch=8,  # Adjust based on your GPU memory
        device=device,
        project='runs/segment',
        name='coronary_arteries',
        save=True,
        save_period=10,
        val=True,
        plots=True,
        verbose=True,
        patience=20,  # Early stopping patience
        lr0=0.01,
        lrf=0.1,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        pose=12.0,
        kobj=1.0,
        label_smoothing=0.0,
        nbs=64,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0
    )
    
    # Save the best model
    best_model_path = 'runs/segment/coronary_arteries/weights/best.pt'
    if os.path.exists(best_model_path):
        print(f"Best model saved at: {{best_model_path}}")
    
    # Validate on test set if available
    try:
        test_results = model.val(data='{dataset_root.absolute()}/data.yaml', split='test')
        print(f"Test results: {{test_results}}")
    except Exception as e:
        print(f"Test validation failed: {{e}}")

if __name__ == "__main__":
    main()
"""
    
    script_path = dataset_root / 'train_yolo.py'
    with open(script_path, 'w') as f:
        f.write(training_script)
    
    # Make script executable
    os.chmod(script_path, 0o755)
    
    print(f"Training script created: {script_path}")
    return script_path


def create_inference_script(dataset_root):
    """
    Create inference script for trained YOLO model.
    """
    inference_script = f"""#!/usr/bin/env python3
\"\"\"
Run inference with trained YOLO segmentation model.
\"\"\"

from ultralytics import YOLO
import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

def load_classes(classes_file):
    \"\"\"Load class names from file.\"\"\"
    with open(classes_file, 'r') as f:
        return [line.strip() for line in f.readlines()]

def predict_single_image(model, image_path, save_path=None, conf_threshold=0.25):
    \"\"\"Run prediction on a single image.\"\"\"
    # Run prediction
    results = model(image_path, conf=conf_threshold)
    
    # Process results
    for r in results:
        # Plot results
        im_array = r.plot()  # plot a BGR numpy array of predictions
        
        if save_path:
            cv2.imwrite(save_path, im_array)
            print(f"Prediction saved to: {{save_path}}")
        else:
            # Convert BGR to RGB for matplotlib
            im_rgb = cv2.cvtColor(im_array, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(12, 8))
            plt.imshow(im_rgb)
            plt.axis('off')
            plt.title(f"Prediction: {{Path(image_path).name}}")
            plt.show()
    
    return results

def predict_directory(model, images_dir, output_dir, conf_threshold=0.25):
    \"\"\"Run predictions on all images in a directory.\"\"\"
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Find all image files
    image_files = []
    for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
        image_files.extend(images_dir.glob(f'*{{ext}}'))
        image_files.extend(images_dir.glob(f'*{{ext.upper()}}'))
    
    print(f"Found {{len(image_files)}} images in {{images_dir}}")
    
    for img_path in image_files:
        save_path = output_dir / f"pred_{{img_path.name}}"
        predict_single_image(model, str(img_path), str(save_path), conf_threshold)

def main():
    parser = argparse.ArgumentParser(description='YOLO Segmentation Inference')
    parser.add_argument('--model', default='runs/segment/coronary_arteries/weights/best.pt',
                       help='Path to trained model')
    parser.add_argument('--image', help='Path to single image for prediction')
    parser.add_argument('--images-dir', help='Directory containing images for batch prediction')
    parser.add_argument('--output-dir', default='predictions', 
                       help='Output directory for predictions')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Load model
    try:
        model = YOLO(args.model)
        print(f"Loaded model: {{args.model}}")
    except Exception as e:
        print(f"Error loading model: {{e}}")
        return
    
    if args.image:
        # Single image prediction
        predict_single_image(model, args.image, conf_threshold=args.conf)
    elif args.images_dir:
        # Batch prediction
        predict_directory(model, args.images_dir, args.output_dir, args.conf)
    else:
        print("Please specify either --image or --images-dir")

if __name__ == "__main__":
    main()
"""
    
    script_path = dataset_root / 'inference_yolo.py'
    with open(script_path, 'w') as f:
        f.write(inference_script)
    
    os.chmod(script_path, 0o755)
    print(f"Inference script created: {script_path}")
    return script_path


def main():
    parser = argparse.ArgumentParser(description='Prepare YOLO training dataset')
    parser.add_argument('--images', default='dataset/images',
                       help='Directory containing images')
    parser.add_argument('--labels', default='dataset/labels',
                       help='Directory containing YOLO labels')
    parser.add_argument('--output', default='yolo_dataset',
                       help='Output directory for structured dataset')
    parser.add_argument('--train-split', type=float, default=0.8,
                       help='Training set fraction')
    parser.add_argument('--val-split', type=float, default=0.1,
                       help='Validation set fraction')
    parser.add_argument('--test-split', type=float, default=0.1,
                       help='Test set fraction')
    parser.add_argument('--model', default='yolov8n-seg.pt',
                       help='YOLO model to use (yolov8n-seg.pt, yolov8s-seg.pt, etc.)')
    
    args = parser.parse_args()
    
    # Validate splits
    if abs(args.train_split + args.val_split + args.test_split - 1.0) > 0.001:
        print("Error: Train, validation, and test splits must sum to 1.0")
        return
    
    # Create dataset structure
    dataset_root = create_yolo_dataset_structure(
        images_dir=args.images,
        labels_dir=args.labels,
        output_dir=args.output,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split
    )
    
    # Create YOLO configuration
    classes_file = Path(args.labels) / 'classes.txt'
    config_path = create_yolo_config(dataset_root, classes_file)
    
    # Create training script
    train_script = create_training_script(dataset_root, args.model)
    
    # Create inference script
    inference_script = create_inference_script(dataset_root)
    
    print("\\n" + "="*60)
    print("DATASET PREPARATION COMPLETE!")
    print("="*60)
    print(f"Dataset structure: {dataset_root}")
    print(f"Configuration file: {config_path}")
    print(f"Training script: {train_script}")
    print(f"Inference script: {inference_script}")
    print("\\nNext steps:")
    print("1. Install ultralytics: pip install ultralytics")
    print(f"2. Run training: cd {dataset_root} && python train_yolo.py")
    print("3. Monitor training in runs/segment/coronary_arteries/")
    print("4. Run inference: python inference_yolo.py --image path/to/image.png")

if __name__ == "__main__":
    main()
