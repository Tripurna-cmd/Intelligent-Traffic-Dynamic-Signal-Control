
from pathlib import Path

import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

print("=" * 55)
print("INTELLIGENT TRAFFIC CONTROL SYSTEM")
print("ENVIRONMENT TEST")
print("=" * 55)

print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)

device = "cpu"

print("\nProcessing Device:", device)
print("CUDA Available:", torch.cuda.is_available())

model_path = ROOT / "models" / "yolo" / "yolo11n.pt"
model_path.parent.mkdir(parents=True, exist_ok=True)

print("\nLoading YOLO11 Nano model...")

model = YOLO(str(model_path))

print("YOLO model loaded successfully!")

image = np.zeros((640, 640, 3), dtype=np.uint8)

model.predict(
    source=image,
    device=device,
    imgsz=640,
    conf=0.40,
    verbose=False
)

print("Inference test successful!")

print("\n" + "=" * 55)
print("ALL ENVIRONMENT CHECKS PASSED")
print("PROJECT IS READY FOR DEVELOPMENT")
print("=" * 55)
