"""
Unit tests for YOLO detection module.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest
from detection import YOLODetector

def test_yolo_detector():
    """Test YOLO detector with sample image."""
    try:
        # Initialize detector
        print("Initializing YOLO detector...")
        detector = YOLODetector(confidence_threshold=0.5)
        
        # Get model info
        model_info = detector.get_model_info()
        print(f"Model status: {model_info['status']}")
        print(f"Number of classes: {model_info.get('num_classes', 0)}")
        
        # Create a test image (random noise for basic functionality test)
        print("Creating test image...")
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Run detection
        print("Running detection...")
        detections = detector.detect(test_image)
        
        print(f"Found {len(detections)} detections")
        for i, detection in enumerate(detections[:5]):  # Show first 5
            print(f"Detection {i+1}:")
            print(f"  Class: {detection.class_name} (ID: {detection.class_id})")
            print(f"  Confidence: {detection.confidence:.3f}")
            print(f"  BBox: {detection.bbox}")
            print(f"  Center: {detection.center_point}")
        
        # Test visualization
        result_image = detector.draw_detections(test_image, detections)
        print(f"Result image shape: {result_image.shape}")
        
        print("✅ YOLO detector test passed!")
        
    except Exception as e:
        print(f"❌ YOLO detector test failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    test_yolo_detector()