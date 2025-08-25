import cv2
import torch
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
import numpy as np

# Ścieżka do przykładowego obrazu PNG
IMAGE_PATH = "example.png"  # Podmień na własny obraz PNG
# Ścieżka do checkpointu SAM (automatyczne pobranie, jeśli nie istnieje)
SAM_CHECKPOINT = "sam_vit_h_4b8939.pth"
SAM_TYPE = "vit_h"

# Pobierz checkpoint, jeśli nie istnieje
import os
import requests

def download_sam_checkpoint():
    if not os.path.exists(SAM_CHECKPOINT):
        print("Pobieranie checkpointu SAM...")
        url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
        r = requests.get(url, allow_redirects=True)
        open(SAM_CHECKPOINT, 'wb').write(r.content)
        print("Checkpoint pobrany.")
    else:
        print("Checkpoint już istnieje.")

def main():
    download_sam_checkpoint()
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(f"Nie znaleziono obrazu: {IMAGE_PATH}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device)
    predictor = SamPredictor(sam)
    predictor.set_image(image)

    # Przykładowy punkt startowy (środek obrazu)
    input_point = np.array([[image.shape[1]//2, image.shape[0]//2]])
    input_label = np.array([1])

    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True
    )

    # Wizualizacja
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    for mask in masks:
        plt.contour(mask, colors='r', linewidths=2)
    plt.title("Segmentacja tętnic (SAM)")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()
