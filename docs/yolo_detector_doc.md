# Documentation of yolo_detector.py
The yolo_detector.py is a sophisticated wrapper around the Ultralytics YOLOv8 model, specifically designed for railway surveillance object detection. Here's
how it works:

🏗️ Architecture Overview

The YOLO detector provides a high-level interface that:
- Loads YOLOv8 models with safe tensor loading
- Processes images through the YOLO neural network
- Converts results into structured detection objects
- Provides visualization tools for debugging

📋 Core Components

1. DetectionResult Data Model (yolo_detector.py:20-35)

Pydantic model that standardizes detection output:
DetectionResult(
    class_id=0,                    # COCO class ID (0=person, 2=car, etc.)
    class_name="person",           # Human-readable name
    confidence=0.87,               # Detection confidence (0.0-1.0)
    bbox=[100, 150, 80, 120],     # [x, y, width, height] in pixels
    center_point=[140, 210]        # [center_x, center_y] in pixels
)

2. YOLODetector Class (yolo_detector.py:38-275)

Main detection engine with model management and inference.

🔄 Detection Pipeline

Step 1: Model Loading (yolo_detector.py:72-109)

detector = YOLODetector(model_path="yolov8n.pt", confidence_threshold=0.5)

Safe Model Loading Process:
# Temporarily override torch.load to allow model weights
def safe_load(*args, **kwargs):
    kwargs['weights_only'] = False  # Required for YOLO models
    return original_load(*args, **kwargs)

torch.load = safe_load
self.model = YOLO(self.model_path)  # Load YOLOv8 model
torch.load = original_load          # Restore original loader

What happens:
- Downloads YOLOv8 weights if not found locally
- Loads model into GPU memory (if available) or CPU
- Extracts 80 COCO class names (person, car, truck, train, etc.)
- Validates model architecture compatibility

Step 2: Image Detection (yolo_detector.py:111-177)

Input Processing:

detections = detector.detect(image, conf_threshold=0.7)

Image Validation:
- Checks if model is loaded
- Validates image is not None or empty
- Uses provided confidence threshold or default

YOLO Inference:

results = self.model(image, conf=threshold, verbose=False)

What YOLOv8 does internally:
1. Preprocessing: Resizes image to model input size (640x640)
2. Neural Network: Runs image through CNN layers
3. Feature Extraction: Detects objects at multiple scales
4. Non-Max Suppression: Removes duplicate detections
5. Confidence Filtering: Keeps detections above threshold

Result Processing:

for result in results:
    boxes = result.boxes
    for box in boxes:
        class_id = int(box.cls[0])           # Extract class ID
        confidence = float(box.conf[0])       # Extract confidence
        bbox_coords = box.xywh[0].tolist()   # Get bounding box

Coordinate Conversion:
# YOLOv8 returns [center_x, center_y, width, height]
center_x, center_y, width, height = bbox_coords

# Convert to standard [x, y, width, height] format
x = center_x - width / 2   # Top-left x
y = center_y - height / 2  # Top-left y

🎯 Railway-Specific Object Classes

YOLOv8 is pre-trained on COCO dataset with 80 classes, relevant for railway surveillance:

Transportation Objects:

- Class 2: car - Vehicles at crossings
- Class 3: motorcycle - Two-wheelers
- Class 5: bus - Public transportation
- Class 7: truck - Heavy vehicles
- Class 6: train - Railway trains

People & Safety:

- Class 0: person - Pedestrians crossing
- Class 1: bicycle - Cyclists

Infrastructure:

- Class 9: traffic light - Crossing signals
- Class 11: stop sign - Warning signs

📊 Detection Output Example

For a railway crossing image, the detector might return:
[
    DetectionResult(
        class_id=2, class_name="car", confidence=0.89,
        bbox=[245, 180, 120, 80], center_point=[305, 220]
    ),
    DetectionResult(
        class_id=0, class_name="person", confidence=0.76,
        bbox=[150, 200, 40, 100], center_point=[170, 250]
    ),
    DetectionResult(
        class_id=6, class_name="train", confidence=0.95,
        bbox=[0, 100, 400, 150], center_point=[200, 175]
    )
]

🖼️ Visualization Features

Drawing Detections (yolo_detector.py:208-257)

annotated_image = detector.draw_detections(image, detections)

What it draws:
- Green bounding boxes around detected objects
- Class labels with confidence scores
- Background rectangles for text readability

Example output:
┌─────────────────────┐
│ car: 0.89          │ ← Label with confidence
└─────────────────────┘
┌─────────────────────┐
│                     │
│     [Car Image]     │ ← Green bounding box
│                     │
└─────────────────────┘

🔧 Configuration & Usage

Basic Usage:

from detection import YOLODetector
import cv2

# Initialize detector
detector = YOLODetector(
    model_path="yolov8n.pt",      # Nano model (fastest)
    confidence_threshold=0.6       # 60% confidence minimum
)

# Detect in image file
detections = detector.predict_image("railway_crossing.jpg")

# Or detect in video frame
frame = cv2.imread("frame.jpg")
detections = detector.detect(frame, conf_threshold=0.8)

# Process results
for detection in detections:
    if detection.class_name in ["car", "person", "train"]:
        print(f"⚠️ {detection.class_name} detected at {detection.center_point}")

Model Variants:

- yolov8n.pt: Nano (fastest, least accurate)
- yolov8s.pt: Small (balanced)
- yolov8m.pt: Medium (more accurate)
- yolov8l.pt: Large (most accurate, slowest)

⚡ Performance Characteristics

Speed vs Accuracy Trade-offs:

- YOLOv8n: ~2ms inference, good for real-time
- YOLOv8s: ~4ms inference, better accuracy
- YOLOv8m: ~8ms inference, high accuracy

Memory Usage:

- Model Loading: 50-200MB depending on variant
- Inference: Minimal additional memory per detection

Railway Surveillance Optimization:

- Frame Resizing: Standardized to 640x480 for consistency
- Confidence Thresholding: Filters false positives
- Multi-threaded Compatible: Thread-safe for video processing
- Error Handling: Graceful failure for corrupted images

🛡️ Safety & Error Handling

Torch Loading Safety (yolo_detector.py:82-98)

The detector handles PyTorch's security restrictions:
# YOLO models require unsafe loading due to custom layers
kwargs['weights_only'] = False  # Safe for official YOLO models

Comprehensive Error Handling:

- FileNotFoundError: Model weights not found
- ValueError: Invalid images or unloaded models
- Exception: Network inference failures
- Graceful Degradation: Returns empty list on failure

🎯 Railway Surveillance Integration

In the context of railway surveillance, this detector:
1. Identifies Hazards: Cars, people on tracks
2. Monitors Traffic: Vehicle types and counts
3. Safety Compliance: Barrier detection, signal recognition
4. Real-time Processing: 15-30 FPS capability
5. Alert Generation: Triggers warnings for dangerous situations

The YOLO detector serves as the "eyes" of the railway surveillance system, providing the computer vision foundation for safety monitoring and automated alert
generation.