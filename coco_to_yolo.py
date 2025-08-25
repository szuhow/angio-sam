import json
import os
import argparse
from tqdm import tqdm
from collections import defaultdict

def coco_segmentation_to_yolo(segmentation, img_width, img_height):
    """
    Convert COCO segmentation format to YOLO segmentation format.
    
    COCO segmentation: List of polygons [[x1,y1,x2,y2,...]]
    YOLO segmentation: Normalized polygon coordinates [x1,y1,x2,y2,...]
    
    Args:
        segmentation: COCO format segmentation
        img_width: Image width in pixels
        img_height: Image height in pixels
        
    Returns:
        YOLO format segmentation (normalized coordinates)
    """
    if not segmentation or len(segmentation) == 0:
        return []
    
    # Take the first polygon (most segmentations have only one)
    polygon = segmentation[0]
    
    # Normalize coordinates
    normalized_polygon = []
    for i in range(0, len(polygon), 2):
        if i + 1 < len(polygon):
            x = polygon[i] / img_width
            y = polygon[i + 1] / img_height
            normalized_polygon.extend([x, y])
    
    return normalized_polygon


def convert_coco_to_yolo(use_segmentation=True, bbox_only=False):
    """
    Convert COCO annotations to YOLO format.
    
    Args:
        use_segmentation: If True, convert segmentation; if False, convert bbox only
        bbox_only: If True, force bbox conversion even if segmentation exists
    """
    # Ścieżki
    COCO_ANN_PATH = "dataset/annotations/seg_train.json"
    IMAGES_DIR = "dataset/images"
    YOLO_LABELS_DIR = "dataset/labels"

    os.makedirs(YOLO_LABELS_DIR, exist_ok=True)

    # Wczytaj adnotacje COCO
    print(f"Loading COCO annotations from: {COCO_ANN_PATH}")
    with open(COCO_ANN_PATH, "r") as f:
        coco = json.load(f)

    # Mapowanie id obrazów na nazwy plików
    id2filename = {img["id"]: img["file_name"] for img in coco["images"]}
    # Mapowanie id kategorii na indeks klasy (YOLO: 0,1,...)
    cat2idx = {cat["id"]: i for i, cat in enumerate(coco["categories"])}

    # Zapisz nazwy klas do pliku
    classes_file = os.path.join(YOLO_LABELS_DIR, 'classes.txt')
    with open(classes_file, 'w') as f:
        for cat in coco["categories"]:
            f.write(f"{cat['name']}\n")
    print(f"Saved class names to: {classes_file}")

    # Grupuj adnotacje po obrazie
    imgid2anns = defaultdict(list)
    for ann in coco["annotations"]:
        imgid2anns[ann["image_id"]].append(ann)

    print(f"Processing {len(coco['images'])} images...")
    print(f"Mode: {'Segmentation' if use_segmentation and not bbox_only else 'Bounding Box'}")

    for img in tqdm(coco["images"]):
        img_id = img["id"]
        img_name = img["file_name"]
        width = img["width"]
        height = img["height"]
        anns = imgid2anns[img_id]
        yolo_lines = []
        
        for ann in anns:
            cat_id = ann["category_id"]
            class_idx = cat2idx[cat_id]
            
            if use_segmentation and not bbox_only and 'segmentation' in ann and ann['segmentation']:
                # Convert segmentation
                segmentation = coco_segmentation_to_yolo(
                    ann['segmentation'], width, height
                )
                if segmentation:
                    # Format: class_id x1 y1 x2 y2 ... xn yn
                    seg_str = ' '.join([f"{coord:.6f}" for coord in segmentation])
                    yolo_lines.append(f"{class_idx} {seg_str}")
            else:
                # Convert bounding box
                if 'bbox' in ann:
                    # COCO bbox: [x_min, y_min, width, height]
                    x, y, w, h = ann["bbox"]
                    # YOLO bbox: x_center, y_center, w, h (wszystko znormalizowane do [0,1])
                    x_c = (x + w/2) / width
                    y_c = (y + h/2) / height
                    w_norm = w / width
                    h_norm = h / height
                    yolo_lines.append(f"{class_idx} {x_c:.6f} {y_c:.6f} {w_norm:.6f} {h_norm:.6f}")
        
        # Zapisz plik txt
        if yolo_lines:  # Only save if there are annotations
            label_path = os.path.join(YOLO_LABELS_DIR, os.path.splitext(img_name)[0] + ".txt")
            with open(label_path, "w") as f:
                f.write("\n".join(yolo_lines) + "\n")

    print(f"Konwersja zakończona. Etykiety zapisane w {YOLO_LABELS_DIR}")
    print(f"Liczba przetworzonych obrazów: {len([img for img in coco['images'] if img['id'] in imgid2anns])}")


def main():
    parser = argparse.ArgumentParser(description='Convert COCO annotations to YOLO format')
    parser.add_argument('--bbox-only', action='store_true', 
                       help='Convert bounding boxes only (ignore segmentation)')
    parser.add_argument('--segmentation', action='store_true', default=True,
                       help='Convert segmentation (default)')
    
    args = parser.parse_args()
    
    # Convert
    convert_coco_to_yolo(
        use_segmentation=not args.bbox_only,
        bbox_only=args.bbox_only
    )


if __name__ == "__main__":
    # If run without arguments, use segmentation by default
    import sys
    if len(sys.argv) == 1:
        convert_coco_to_yolo(use_segmentation=True, bbox_only=False)
    else:
        main()
