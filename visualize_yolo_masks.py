import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGES_DIR = "dataset/images"
LABELS_DIR = "dataset/labels"

# Pobierz przykładowe obrazy i odpowiadające im etykiety YOLO
image_files = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.png')]

for img_name in image_files[:5]:  # Wyświetl 5 pierwszych
    img_path = os.path.join(IMAGES_DIR, img_name)
    label_path = os.path.join(LABELS_DIR, os.path.splitext(img_name)[0] + ".txt")
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, x_c, y_c, bw, bh = map(float, parts)
                x_c, y_c, bw, bh = x_c * w, y_c * h, bw * w, bh * h
                x1 = int(x_c - bw/2)
                y1 = int(y_c - bh/2)
                x2 = int(x_c + bw/2)
                y2 = int(y_c + bh/2)
                mask[y1:y2, x1:x2] = 1
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.title("Obraz oryginalny")
    plt.imshow(image)
    plt.axis("off")
    plt.subplot(1,2,2)
    plt.title("Maska YOLO (bbox)")
    plt.imshow(image)
    plt.imshow(mask, alpha=0.5, cmap="Reds")
    plt.axis("off")
    plt.show()
