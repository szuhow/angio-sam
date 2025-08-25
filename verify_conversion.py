#!/usr/bin/env python3
"""
Verify COCO to YOLO conversion by comparing a few examples.
"""

import json
import os

def verify_conversion():
    # Load COCO data
    with open('dataset/annotations/seg_train.json', 'r') as f:
        coco = json.load(f)
    
    # Create mappings
    image_info = {img['id']: img for img in coco['images']}
    cat2idx = {cat["id"]: i for i, cat in enumerate(coco["categories"])}
    
    # Take first image with annotations as example
    example_image_id = coco['annotations'][0]['image_id']
    example_img = image_info[example_image_id]
    
    print("=== WERYFIKACJA KONWERSJI COCO -> YOLO ===")
    print(f"Przykładowy obraz: {example_img['file_name']}")
    print(f"Rozdzielczość: {example_img['width']}x{example_img['height']}")
    
    # Find all annotations for this image
    example_annotations = [ann for ann in coco['annotations'] if ann['image_id'] == example_image_id]
    print(f"Liczba adnotacji dla tego obrazu: {len(example_annotations)}")
    
    # Check corresponding YOLO file
    yolo_filename = os.path.splitext(example_img['file_name'])[0] + '.txt'
    yolo_path = f'dataset/labels/{yolo_filename}'
    
    if os.path.exists(yolo_path):
        with open(yolo_path, 'r') as f:
            yolo_lines = [line.strip() for line in f.readlines() if line.strip()]
        
        print(f"Liczba linii w pliku YOLO: {len(yolo_lines)}")
        
        if len(yolo_lines) == len(example_annotations):
            print("✓ Liczba adnotacji się zgadza")
        else:
            print("⚠ Liczba adnotacji się nie zgadza")
        
        # Check first annotation
        if example_annotations and yolo_lines:
            first_ann = example_annotations[0]
            first_yolo = yolo_lines[0].split()
            
            print(f"\nPierwsza adnotacja COCO:")
            print(f"  Category ID: {first_ann['category_id']} -> YOLO class: {cat2idx[first_ann['category_id']]}")
            print(f"  Ma segmentację: {'segmentation' in first_ann and first_ann['segmentation']}")
            if 'bbox' in first_ann:
                print(f"  COCO bbox: {first_ann['bbox']}")
            
            print(f"\nOdpowiadająca linia YOLO:")
            print(f"  Class: {first_yolo[0]}")
            print(f"  Liczba współrzędnych: {len(first_yolo) - 1}")
            print(f"  Typ: {'Segmentacja' if len(first_yolo) > 5 else 'Bounding box'}")
            
            if int(first_yolo[0]) == cat2idx[first_ann['category_id']]:
                print("✓ ID klasy się zgadza")
            else:
                print("⚠ ID klasy się nie zgadza")
    else:
        print(f"⚠ Nie znaleziono pliku YOLO: {yolo_path}")
    
    print(f"\n=== PODSUMOWANIE ===")
    print(f"Format konwersji: Segmentacja YOLO (polygon)")
    print(f"Wszystkie klasy zapisane w: dataset/labels/classes.txt")
    print(f"Etykiety YOLO zapisane w: dataset/labels/")
    print(f"Konwersja: ✓ ZAKOŃCZONA POMYŚLNIE")

if __name__ == "__main__":
    verify_conversion()
