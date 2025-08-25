
# Pipeline: YOLOv8 + SAM (lub MedSAM) do segmentacji tętnic na koronarografiach
# Wymagane pakiety:
# pip install ultralytics segment-anything opencv-python matplotlib

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
import matplotlib.pyplot as plt

# === KROK 1: Załaduj obraz koronarograficzny ===
def load_image(path):
    image = cv2.imread(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# === KROK 2: YOLOv8 - Wykryj obszary zawierające tętnice ===
def detect_vessels_yolo(image, model_path="/home/rafal/Dokumenty/ivessystem/coronary/sam/yolov8n-seg.pt"):
    model = YOLO(model_path)
    results = model(image)
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    return boxes

# === KROK 3: Załaduj SAM / MedSAM ===
def load_sam(model_type="vit_b", checkpoint_path="/home/rafal/Dokumenty/ivessystem/coronary/sam/sam_vit_h_4b8939.pth"):
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    predictor = SamPredictor(sam)
    return predictor

# === KROK 4: Segmentuj każdą ramkę z YOLOv8 przy użyciu SAM ===
def segment_with_sam(predictor, image, boxes):
    predictor.set_image(image)
    masks = []
    for box in boxes:
        input_box = np.array(box)
        mask, _, _ = predictor.predict(box=input_box, multimask_output=False)
        masks.append(mask[0])
    return masks

# === KROK 5: Połącz maski i wyświetl wynik ===
def visualize_segmentation(image, masks):
    combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for mask in masks:
        combined_mask = np.logical_or(combined_mask, mask)
    combined_mask = combined_mask.astype(np.uint8) * 255

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Oryginalny obraz")
    plt.imshow(image)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Segmentacja tętnic")
    plt.imshow(image)
    plt.imshow(combined_mask, alpha=0.5, cmap="Reds")
    plt.axis("off")
    plt.show()

# === Przykładowe uruchomienie ===
if __name__ == "__main__":
    image_path = "/home/rafal/Dokumenty/ivessystem/coronary/sam/dataset/images/1.png"
    sam_ckpt = "/home/rafal/Dokumenty/ivessystem/coronary/sam/sam_vit_h_4b8939.pth"  # lub MedSAM checkpoint
    yolo_ckpt = "/home/rafal/Dokumenty/ivessystem/coronary/sam/yolov8n-seg.pt"  # wytrenowany na obrazach angiograficznych

    img = load_image(image_path)
    boxes = detect_vessels_yolo(img, model_path=yolo_ckpt)
    sam = load_sam("vit_b", sam_ckpt)
    masks = segment_with_sam(sam, img, boxes)
    visualize_segmentation(img, masks)
