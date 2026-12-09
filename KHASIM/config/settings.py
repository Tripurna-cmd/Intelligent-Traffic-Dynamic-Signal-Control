
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parents[1]

# Project directories
VIDEO_DIR = BASE_DIR / "videos"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

# YOLO model configuration
YOLO_MODEL = MODEL_DIR / "yolo" / "yolo11n.pt"

DEVICE = "cpu"
IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.40
IOU_THRESHOLD = 0.45

# Video configuration
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
TARGET_FPS = 10

# COCO vehicle classes
VEHICLE_CLASSES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# Bounding box colors (BGR)
VEHICLE_COLORS = {
    "Car": (0, 255, 0),
    "Motorcycle": (255, 200, 0),
    "Bus": (0, 165, 255),
    "Truck": (0, 0, 255)
}

# Traffic directions
DIRECTIONS = ["North", "South", "East", "West"]

# Video sources
VIDEO_SOURCES = {
    "North": VIDEO_DIR / "north.avi",
    "South": VIDEO_DIR / "south.avi",
    "East": VIDEO_DIR / "east.avi",
    "West": VIDEO_DIR / "west.avi"
}

DIRECTIONS = ["North", "South", "East", "West"]
