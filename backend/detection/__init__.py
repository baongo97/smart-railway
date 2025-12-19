"""
Detection module for YOLO-based object detection.
"""

from .yolo_detector import YOLODetector, DetectionResult

__all__ = ["YOLODetector", "DetectionResult"]