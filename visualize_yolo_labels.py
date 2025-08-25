#!/usr/bin/env python3
"""
Visualize YOLO segmentation labels on images.
Shows original image with overlaid segmentation masks.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon
import os
import random
import argparse
from pathlib import Path


def load_class_names(classes_file):
    """Load class names from classes.txt file."""
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    return classes


def parse_yolo_segmentation(label_file, img_width, img_height):
    """
    Parse YOLO segmentation format and convert to pixel coordinates.
    
    Args:
        label_file: Path to YOLO label file
        img_width: Image width in pixels
        img_height: Image height in pixels
        
    Returns:
        List of dictionaries with class_id and polygon coordinates
    """
    annotations = []
    
    with open(label_file, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        parts = line.split()
        class_id = int(parts[0])
        
        # Convert normalized coordinates to pixel coordinates
        coords = []
        for i in range(1, len(parts), 2):
            if i + 1 < len(parts):
                x = float(parts[i]) * img_width
                y = float(parts[i + 1]) * img_height
                coords.append([x, y])
        
        annotations.append({
            'class_id': class_id,
            'polygon': np.array(coords)
        })
    
    return annotations


def generate_colors(num_classes):
    """Generate distinct colors for each class."""
    colors = []
    for i in range(num_classes):
        # Generate HSV colors and convert to RGB
        hue = i / num_classes
        saturation = 0.7 + (i % 3) * 0.1  # Vary saturation
        value = 0.8 + (i % 2) * 0.2       # Vary brightness
        
        # Convert HSV to RGB
        import colorsys
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        colors.append([int(c * 255) for c in rgb])
    
    return colors


def visualize_single_image(image_path, label_path, classes, colors, save_path=None):
    """
    Visualize a single image with its YOLO segmentation labels.
    
    Args:
        image_path: Path to image file
        label_path: Path to YOLO label file
        classes: List of class names
        colors: List of colors for each class
        save_path: Optional path to save visualization
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_height, img_width = image.shape[:2]
    
    # Parse YOLO labels
    if not os.path.exists(label_path):
        print(f"Warning: Label file not found {label_path}")
        annotations = []
    else:
        annotations = parse_yolo_segmentation(label_path, img_width, img_height)
    
    # Create visualization
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)
    ax.set_title(f"Image: {os.path.basename(image_path)} | Annotations: {len(annotations)}")
    
    # Draw segmentation masks
    for ann in annotations:
        class_id = ann['class_id']
        polygon = ann['polygon']
        
        if class_id < len(classes) and class_id < len(colors):
            class_name = classes[class_id]
            color = np.array(colors[class_id]) / 255.0
            
            # Draw filled polygon with transparency
            poly_patch = Polygon(polygon, closed=True, 
                               facecolor=color, alpha=0.3, 
                               edgecolor=color, linewidth=2)
            ax.add_patch(poly_patch)
            
            # Add class label
            if len(polygon) > 0:
                centroid_x = np.mean(polygon[:, 0])
                centroid_y = np.mean(polygon[:, 1])
                ax.text(centroid_x, centroid_y, class_name, 
                       color='white', fontsize=10, fontweight='bold',
                       ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7))
    
    ax.set_xlim(0, img_width)
    ax.set_ylim(img_height, 0)  # Flip Y axis to match image coordinates
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_multiple_images(images_dir, labels_dir, classes_file, num_samples=6, save_dir=None):
    """
    Visualize multiple random images with their segmentation labels.
    
    Args:
        images_dir: Directory containing images
        labels_dir: Directory containing YOLO label files
        classes_file: Path to classes.txt file
        num_samples: Number of images to visualize
        save_dir: Optional directory to save visualizations
    """
    # Load class names
    classes = load_class_names(classes_file)
    colors = generate_colors(len(classes))
    
    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(images_dir).glob(f'*{ext}'))
        image_files.extend(Path(images_dir).glob(f'*{ext.upper()}'))
    
    if len(image_files) == 0:
        print(f"No image files found in {images_dir}")
        return
    
    # Randomly sample images
    sample_images = random.sample(image_files, min(num_samples, len(image_files)))
    
    print(f"Visualizing {len(sample_images)} images from {images_dir}")
    print(f"Classes loaded: {len(classes)} ({', '.join(classes[:10])}{'...' if len(classes) > 10 else ''})")
    
    # Create save directory if specified
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Visualize each selected image
    for i, image_path in enumerate(sample_images):
        # Find corresponding label file
        image_name = image_path.stem
        label_path = Path(labels_dir) / f"{image_name}.txt"
        
        # Create save path if needed
        save_path = None
        if save_dir:
            save_path = Path(save_dir) / f"visualization_{i+1}_{image_name}.png"
        
        print(f"Processing {i+1}/{len(sample_images)}: {image_name}")
        visualize_single_image(str(image_path), str(label_path), classes, colors, str(save_path) if save_path else None)


def main():
    parser = argparse.ArgumentParser(description='Visualize YOLO segmentation labels')
    parser.add_argument('--images', default='dataset/images', 
                       help='Directory containing images')
    parser.add_argument('--labels', default='dataset/labels', 
                       help='Directory containing YOLO label files')
    parser.add_argument('--classes', default='dataset/labels/classes.txt', 
                       help='Path to classes.txt file')
    parser.add_argument('--num-samples', type=int, default=6, 
                       help='Number of images to visualize')
    parser.add_argument('--save-dir', 
                       help='Directory to save visualizations (optional)')
    parser.add_argument('--single-image', 
                       help='Visualize a single specific image')
    
    args = parser.parse_args()
    
    if args.single_image:
        # Visualize single image
        classes = load_class_names(args.classes)
        colors = generate_colors(len(classes))
        
        image_name = Path(args.single_image).stem
        label_path = Path(args.labels) / f"{image_name}.txt"
        
        visualize_single_image(args.single_image, str(label_path), classes, colors)
    else:
        # Visualize multiple images
        visualize_multiple_images(
            images_dir=args.images,
            labels_dir=args.labels,
            classes_file=args.classes,
            num_samples=args.num_samples,
            save_dir=args.save_dir
        )


if __name__ == "__main__":
    main()
