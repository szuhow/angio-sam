# SAM Artery Segmentation

System wspomagania segmentacji tętnic z użyciem Segment Anything Model (SAM) dla obrazów PNG.

## Funkcje
- Automatyczne pobieranie modelu SAM
- Segmentacja przykładowego obrazu PNG
- Wizualizacja wyniku segmentacji

## Wymagania
- Python 3.8+
- PyTorch
- segment-anything
- ultralytics
- opencv-python
- matplotlib

## Uruchomienie
1. Zainstaluj wymagane biblioteki:
   ```bash
   pip install torch opencv-python matplotlib
   pip install git+https://github.com/facebookresearch/segment-anything.git
   pip install ultralytics
   ```
2. Przygotuj checkpointy:
   - YOLOv8: `yolov8-custom.pt` (wytrenowany na obrazach angiograficznych)
   - SAM lub MedSAM: `sam_vit_b.pth` lub odpowiedni checkpoint MedSAM
3. Uruchom skrypt segmentacji:
   ```bash
   python sam_artery_segmentation.py
   ```

## Pliki
- `sam_artery_segmentation.py` – główny skrypt segmentacji
- `coronary_sample.jpg` – przykładowy obraz (podmień na własny obraz koronarografii)
