import torch

# Try to load labels.cache using torch.load (Ultralytics YOLO format)
cache_path = "dataset/labels.cache"
try:
    data = torch.load(cache_path, map_location='cpu', weights_only=False)
    print(f"Type: {type(data)}")
    if isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        print("Sample entry:")
        for k, v in list(data.items())[:1]:
            print(k)
            print(v)
    else:
        print(data)
except Exception as e:
    print(f"Error loading with torch.load: {e}")
