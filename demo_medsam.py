#!/usr/bin/env python3
"""
Demo segmentacji naczyń z użyciem MedSAM (Segment Anything Model) na obrazach testowych.
Wymaga: medsam-lite lub medsam, torch, opencv, matplotlib
"""


import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Wymuś użycie CPU
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from segment_anything.build_sam import build_sam
from segment_anything.predictor import SamPredictor
# Ścieżka do checkpointu MedSAM (np. MedSAM_ViT_B.pth)
CHECKPOINT = "work_dir/MedSAM/medsam_vit_b.pth"  # <- zmień na swój plik .pth jeśli inny

# Katalog z obrazami testowymi
test_images_dir = "yolo_binary_dataset/test/images"
results_dir = "medsam_results"
os.makedirs(results_dir, exist_ok=True)

print(f"📦 Ładowanie MedSAM z: {CHECKPOINT}")
device = 'cpu'
sam = build_sam(checkpoint=CHECKPOINT)
sam.to(device)
predictor = SamPredictor(sam)

# Wybierz kilka obrazów testowych
test_images = list(Path(test_images_dir).glob('*.png'))[:5]
if not test_images:
    print(f"❌ Brak obrazów w {test_images_dir}")
    exit(1)

for i, img_path in enumerate(test_images):
    print(f"\n🖼️ Przetwarzanie: {img_path.name}")
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"❌ Nie można wczytać obrazu: {img_path}")
        continue
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    predictor.set_image(img_rgb)
    # Segmentacja całego obrazu: bbox = cały obraz
    H, W, _ = img_rgb.shape
    input_box = np.array([0, 0, W, H])
    masks, scores, logits = predictor.predict(
        box=input_box,
        multimask_output=False
    )
    mask = masks[0]
    # Wizualizacja
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(img_rgb)
    plt.title('Oryginalny obraz')
    plt.axis('off')
    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap='gray')
    plt.title('Maska MedSAM')
    plt.axis('off')
    plt.subplot(1, 3, 3)
    overlay = img_rgb.copy()
    overlay[mask > 0] = [255, 0, 0]
    blended = cv2.addWeighted(img_rgb, 0.7, overlay, 0.3, 0)
    plt.imshow(blended)
    plt.title('Nakładka (czerwony = naczynia)')
    plt.axis('off')
    plt.tight_layout()
    out_path = os.path.join(results_dir, f"medsam_{img_path.stem}.png")
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"💾 Wynik zapisany: {out_path}")
    if i == 0:
        plt.show()
    else:
        plt.close()

print(f"\n✅ Demo MedSAM zakończone! Wyniki w: {results_dir}")
