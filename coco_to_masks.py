import os
import numpy as np
from pycocotools.coco import COCO
from PIL import Image

# Ścieżki
ann_file = '/home/rafal/Dokumenty/ivessystem/coronary/sam/dataset/annotations/seg_train.json'
img_dir = '/home/rafal/Dokumenty/ivessystem/coronary/sam/dataset/images/train'
out_dir = '/home/rafal/Dokumenty/ivessystem/coronary/sam/yolo_binary_dataset/train/masks'
os.makedirs(out_dir, exist_ok=True)

coco = COCO(ann_file)
img_ids = coco.getImgIds()

for img_id in img_ids:
    img_info = coco.loadImgs(img_id)[0]
    width, height = img_info['width'], img_info['height']
    mask = np.zeros((height, width), dtype=np.uint8)
    ann_ids = coco.getAnnIds(imgIds=img_id)
    anns = coco.loadAnns(ann_ids)
    for ann in anns:
        m = coco.annToMask(ann)
        mask = np.maximum(mask, m)
    mask_img = Image.fromarray(mask * 255)
    mask_img.save(os.path.join(out_dir, f"{os.path.splitext(img_info['file_name'])[0]}_mask.png"))