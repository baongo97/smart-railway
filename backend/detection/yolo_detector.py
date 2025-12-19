"""
YOLO detector wrapper class for object detection module 
for railway surveillance.
"""
import logging
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from pydantic import BaseModel

# Configure torch to allow unsafe loading for YOLO models
os.environ['TORCH_SERIALIZATION_SAFE_GLOBALS'] = 'False'

logger = logging.getLogger(__name__)


class DetectionResult(BaseModel):
    """
    Detection result data model.
    
    Attributes:
        class_id: Object class identifier
        class_name: Human-readable class name
        confidence: Detection confidence score (0-1)
        bbox: Bounding box coordinates [x, y, width, height]
        center_point: Center coordinates [x, y]
    """
    class_id: int
    class_name: str
    confidence: float
    bbox: List[float]  # [x, y, width, height]
    center_point: List[float]  # [x, y]


class YOLODetector:
    """
    YOLO model wrapper for object detection in railway surveillance.
    
    This class provides a high-level interface for YOLO-based object detection,
    specifically optimized for railway crossing monitoring scenarios.
    
    Attributes:
        model_path: Path to YOLO model weights file
        confidence_threshold: Minimum confidence score for detections
        model: Loaded YOLO model instance
        class_names: Dictionary mapping class IDs to names
    """
    
    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.3
    ):
        """
        Initialize YOLO detector.

        Args:
            model_path: Path to YOLO model weights file
            confidence_threshold: Minimum confidence threshold for detections
        """
        # Auto-detect fine-tuned model if available
        # Reason: Prioritize fine-tuned railway model over base model for better accuracy
        self.model_path = self._resolve_model_path(model_path)
        self.confidence_threshold = confidence_threshold
        self.model: Optional[YOLO] = None
        self.class_names: Dict[int, str] = {}

        # Load model on initialization
        self.load_model()

    def _resolve_model_path(self, default_path: str) -> str:
        """
        Resolve the best available model path.

        Checks for fine-tuned railway model first, falls back to default.

        Args:
            default_path: Default model path

        Returns:
            Path to the best available model
        """
        # List of potential fine-tuned model paths in order of preference
        potential_paths = [
            "yolov8_railway.pt",  # Production fine-tuned model
            "../yolov8_railway.pt",  # Alternative location
            "models/yolov8_railway.pt",  # In models directory
            default_path  # Fallback to provided path
        ]

        for path in potential_paths:
            full_path = Path(path)
            if full_path.exists():
                logger.info(f"Using model: {full_path}")
                if "railway" in str(path):
                    logger.info("Fine-tuned railway model detected and selected")
                return str(full_path)

        logger.warning(f"No fine-tuned model found, using default: {default_path}")
        return default_path

    def load_model(self) -> None:
        """
        Load YOLO model from weights file.
        
        Raises:
            Exception: If model loading fails
        """
        try:
            logger.info(f"Loading YOLO model from {self.model_path}")
            
            # For YOLO models, we need to allow unsafe loading
            # This is safe for official YOLO models from ultralytics
            import torch._utils
            original_load = torch.load
            
            def safe_load(*args, **kwargs):
                kwargs['weights_only'] = False
                return original_load(*args, **kwargs)
            
            # Temporarily replace torch.load
            torch.load = safe_load
            
            try:
                self.model = YOLO(self.model_path)
            finally:
                # Restore original torch.load
                torch.load = original_load
            
            # Extract class names from model
            if self.model.names:
                self.class_names = self.model.names
                logger.info(f"Loaded {len(self.class_names)} classes")
            
            logger.info("YOLO model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise Exception(f"Model loading failed: {e}")
    
    def detect(
        self, 
        image: np.ndarray,
        conf_threshold: Optional[float] = None
    ) -> List[DetectionResult]:
        """
        Perform object detection on image.
        
        Args:
            image: Input image as numpy array (BGR format)
            conf_threshold: Override confidence threshold for this detection
            
        Returns:
            List of detection results
            
        Raises:
            ValueError: If model not loaded or invalid image
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if image is None or image.size == 0:
            raise ValueError("Invalid image provided")
        
        # Use provided threshold or default
        threshold = conf_threshold or self.confidence_threshold
        
        try:
            # Run inference
            results = self.model(image, conf=threshold, verbose=False)
            
            detections = []
            
            # Process results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract detection data
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        bbox_coords = box.xywh[0].tolist()  # [center_x, center_y, width, height]
                        
                        # Convert to [x, y, width, height] format
                        center_x, center_y, width, height = bbox_coords
                        x = center_x - width / 2
                        y = center_y - height / 2
                        
                        # Get class name
                        class_name = self.class_names.get(class_id, f"class_{class_id}")
                        
                        detection = DetectionResult(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=confidence,
                            bbox=[float(x), float(y), float(width), float(height)],
                            center_point=[float(center_x), float(center_y)]
                        )
                        
                        detections.append(detection)
            
            # Log detection results with more detail
            if len(detections) > 0:
                class_counts = {}
                for det in detections:
                    class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1
                logger.info(f"Detected {len(detections)} objects: {dict(class_counts)}")
            else:
                logger.debug("No objects detected in frame")

            return detections
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            raise Exception(f"Detection inference failed: {e}")
    
    def predict_image(self, image_path: str) -> List[DetectionResult]:
        """
        Perform detection on image file.
        
        Args:
            image_path: Path to input image file
            
        Returns:
            List of detection results
            
        Raises:
            FileNotFoundError: If image file not found
            ValueError: If image cannot be loaded
        """
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Cannot load image: {image_path}")
            
            return self.detect(image)
            
        except Exception as e:
            logger.error(f"Image prediction failed: {e}")
            raise
    
    def draw_detections(
        self, 
        image: np.ndarray, 
        detections: List[DetectionResult]
    ) -> np.ndarray:
        """
        Draw detection results on image.
        
        Args:
            image: Input image
            detections: List of detection results
            
        Returns:
            Image with drawn bounding boxes and labels
        """
        result_image = image.copy()
        
        for detection in detections:
            x, y, w, h = detection.bbox
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Background rectangle for text
            cv2.rectangle(
                result_image,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                -1
            )
            
            # Text label
            cv2.putText(
                result_image,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2
            )
        
        return result_image
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.

        Returns:
            Dictionary containing model information
        """
        if self.model is None:
            return {"status": "not_loaded"}

        # Check if this is a fine-tuned railway model
        is_fine_tuned = "railway" in str(self.model_path).lower()

        return {
            "status": "loaded",
            "model_path": self.model_path,
            "model_type": "fine_tuned_railway" if is_fine_tuned else "base_yolo",
            "confidence_threshold": self.confidence_threshold,
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "is_fine_tuned": is_fine_tuned
        }