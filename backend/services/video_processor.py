"""
Video processing service for railway surveillance.

This module handles video stream capture, frame processing, and YOLO detection
integration for real-time railway crossing monitoring.
"""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Generator, Callable, Any
from queue import Queue, Empty

import cv2
import numpy as np

from detection import YOLODetector, DetectionResult
from services.tracking import ObjectTracker, Track

logger = logging.getLogger(__name__)


class VideoStreamConfig:
    """Configuration for video stream processing."""
    
    def __init__(
        self,
        source: str,
        fps_target: float = 15.0,
        frame_buffer_size: int = 10,
        detection_confidence: float = 0.5,
        resize_width: int = 640,
        resize_height: int = 480
    ):
        """
        Initialize video stream configuration.
        
        Args:
            source: Video source (file path, camera index, or URL)
            fps_target: Target FPS for processing
            frame_buffer_size: Size of frame buffer queue
            detection_confidence: YOLO detection confidence threshold
            resize_width: Frame resize width for processing
            resize_height: Frame resize height for processing
        """
        self.source = source
        self.fps_target = fps_target
        self.frame_buffer_size = frame_buffer_size
        self.detection_confidence = detection_confidence
        self.resize_width = resize_width
        self.resize_height = resize_height


class FrameData:
    """Container for frame data and metadata."""
    
    def __init__(self, frame: np.ndarray, timestamp: float, frame_id: int):
        """
        Initialize frame data.
        
        Args:
            frame: OpenCV frame as numpy array
            timestamp: Frame timestamp in seconds
            frame_id: Sequential frame identifier
        """
        self.frame = frame
        self.timestamp = timestamp
        self.frame_id = frame_id
        self.detections: List[DetectionResult] = []
        self.tracks: List[Track] = []


class VideoProcessor:
    """
    Video processing service for railway surveillance.
    
    Handles video stream capture, frame processing, and YOLO detection
    integration for real-time monitoring of railway crossings.
    
    Attributes:
        config: Video stream configuration
        detector: YOLO detector instance
        is_running: Processing status flag
        frame_queue: Queue for frame buffering
        detection_callback: Optional callback for detection results
    """
    
    def __init__(
        self, 
        config: VideoStreamConfig,
        detector: Optional[YOLODetector] = None,
        tracker: Optional[ObjectTracker] = None
    ):
        """
        Initialize video processor.
        
        Args:
            config: Video stream configuration
            detector: YOLO detector instance (creates new if None)
            tracker: Object tracker instance (creates new if None)
        """
        self.config = config
        self.detector = detector or YOLODetector(
            confidence_threshold=config.detection_confidence
        )
        self.tracker = tracker or ObjectTracker()
        
        self.is_running = False
        self.frame_queue = Queue(maxsize=config.frame_buffer_size)
        self.detection_callback: Optional[Callable[[FrameData], None]] = None
        
        # Threading components
        self._capture_thread: Optional[threading.Thread] = None
        self._processing_thread: Optional[threading.Thread] = None
        self._executor = ThreadPoolExecutor(max_workers=2)
        
        # Statistics
        self.stats = {
            "frames_captured": 0,
            "frames_processed": 0,
            "detections_count": 0,
            "tracks_active": 0,
            "fps_actual": 0.0,
            "processing_time_avg": 0.0
        }
        
        # Video capture object
        self._video_capture: Optional[cv2.VideoCapture] = None
    
    def validate_video_source(self) -> bool:
        """
        Validate video source availability and format.
        
        Returns:
            True if source is valid and accessible
            
        Raises:
            ValueError: If source validation fails
        """
        try:
            # Check if source is a file path
            if isinstance(self.config.source, str) and not self.config.source.isdigit():
                source_path = Path(self.config.source)
                if not source_path.exists():
                    raise ValueError(f"Video file not found: {self.config.source}")
                
                # Check file extension
                valid_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}
                if source_path.suffix.lower() not in valid_extensions:
                    logger.warning(f"Unsupported video format: {source_path.suffix}")
            
            # Test video capture
            test_cap = cv2.VideoCapture(self.config.source)
            if not test_cap.isOpened():
                raise ValueError(f"Cannot open video source: {self.config.source}")
            
            # Read a test frame
            ret, frame = test_cap.read()
            test_cap.release()
            
            if not ret or frame is None:
                raise ValueError(f"Cannot read frames from source: {self.config.source}")
            
            logger.info(f"Video source validated: {self.config.source}")
            return True
            
        except Exception as e:
            logger.error(f"Video source validation failed: {e}")
            raise ValueError(f"Invalid video source: {e}")
    
    def _initialize_capture(self) -> cv2.VideoCapture:
        """
        Initialize video capture object.
        
        Returns:
            Configured VideoCapture instance
            
        Raises:
            RuntimeError: If capture initialization fails
        """
        try:
            cap = cv2.VideoCapture(self.config.source)
            
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video source: {self.config.source}")
            
            # Configure capture properties
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resize_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resize_height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for real-time
            
            # Log capture properties
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            
            logger.info(f"Video capture initialized: {actual_width}x{actual_height} @ {actual_fps} FPS")
            
            return cap
            
        except Exception as e:
            logger.error(f"Video capture initialization failed: {e}")
            raise RuntimeError(f"Capture initialization error: {e}")
    
    def _capture_frames(self) -> None:
        """
        Capture frames from video source in separate thread.
        
        This method runs continuously while is_running is True,
        capturing frames and adding them to the processing queue.
        """
        frame_id = 0
        last_fps_time = time.time()
        fps_frame_count = 0
        
        try:
            self._video_capture = self._initialize_capture()
            
            while self.is_running:
                ret, frame = self._video_capture.read()
                
                if not ret:
                    logger.warning("Failed to read frame from video source")
                    if isinstance(self.config.source, str) and not self.config.source.isdigit():
                        # End of file for video files
                        break
                    continue
                
                # Resize frame for processing efficiency
                if frame.shape[:2] != (self.config.resize_height, self.config.resize_width):
                    frame = cv2.resize(
                        frame, 
                        (self.config.resize_width, self.config.resize_height)
                    )
                
                # Create frame data
                frame_data = FrameData(
                    frame=frame,
                    timestamp=time.time(),
                    frame_id=frame_id
                )
                
                # Add to processing queue (non-blocking)
                try:
                    self.frame_queue.put(frame_data, block=False)
                    self.stats["frames_captured"] += 1
                    frame_id += 1
                    
                except:
                    # Queue full, skip frame
                    logger.debug("Frame queue full, skipping frame")
                
                # Calculate FPS
                fps_frame_count += 1
                current_time = time.time()
                if current_time - last_fps_time >= 1.0:
                    self.stats["fps_actual"] = fps_frame_count / (current_time - last_fps_time)
                    fps_frame_count = 0
                    last_fps_time = current_time
                
                # Frame rate limiting
                time.sleep(1.0 / self.config.fps_target)
                
        except Exception as e:
            logger.error(f"Frame capture error: {e}")
        finally:
            if self._video_capture:
                self._video_capture.release()
                self._video_capture = None
    
    def _process_frames(self) -> None:
        """
        Process frames with YOLO detection in separate thread.
        
        This method runs continuously while is_running is True,
        processing frames from the queue and running detection.
        """
        processing_times = []
        
        while self.is_running:
            try:
                # Get frame from queue with timeout
                frame_data = self.frame_queue.get(timeout=1.0)
                
                # Process frame
                start_time = time.time()
                
                # Run YOLO detection
                detections = self.detector.detect(
                    frame_data.frame,
                    conf_threshold=self.config.detection_confidence
                )
                
                frame_data.detections = detections
                
                # Update tracking with current detections
                tracks = self.tracker.update(detections)
                frame_data.tracks = tracks
                
                # Update statistics
                processing_time = time.time() - start_time
                processing_times.append(processing_time)
                
                # Keep only last 100 processing times for average
                if len(processing_times) > 100:
                    processing_times.pop(0)
                
                self.stats["frames_processed"] += 1
                self.stats["detections_count"] += len(detections)
                self.stats["tracks_active"] = len(tracks)
                self.stats["processing_time_avg"] = sum(processing_times) / len(processing_times)
                
                # Call detection callback if provided
                if self.detection_callback:
                    try:
                        self.detection_callback(frame_data)
                    except Exception as e:
                        logger.error(f"Detection callback error: {e}")
                
                # Mark task as done
                self.frame_queue.task_done()
                
            except Empty:
                # No frame in queue, continue
                continue
            except Exception as e:
                logger.error(f"Frame processing error: {e}")
    
    def start(self, detection_callback: Optional[Callable[[FrameData], None]] = None) -> None:
        """
        Start video processing.
        
        Args:
            detection_callback: Optional callback function called for each processed frame
            
        Raises:
            RuntimeError: If already running or validation fails
        """
        if self.is_running:
            raise RuntimeError("Video processor already running")
        
        try:
            # Validate video source
            self.validate_video_source()
            
            # Set callback
            self.detection_callback = detection_callback
            
            # Reset statistics
            self.stats = {
                "frames_captured": 0,
                "frames_processed": 0,
                "detections_count": 0,
                "tracks_active": 0,
                "fps_actual": 0.0,
                "processing_time_avg": 0.0
            }
            
            # Start processing
            self.is_running = True
            
            # Start capture thread
            self._capture_thread = threading.Thread(
                target=self._capture_frames,
                name="FrameCapture",
                daemon=True
            )
            self._capture_thread.start()
            
            # Start processing thread
            self._processing_thread = threading.Thread(
                target=self._process_frames,
                name="FrameProcessing",
                daemon=True
            )
            self._processing_thread.start()
            
            logger.info("Video processor started successfully")
            
        except Exception as e:
            self.is_running = False
            logger.error(f"Failed to start video processor: {e}")
            raise RuntimeError(f"Start failed: {e}")
    
    def stop(self, timeout: float = 5.0) -> None:
        """
        Stop video processing.
        
        Args:
            timeout: Maximum time to wait for threads to stop
        """
        if not self.is_running:
            return
        
        logger.info("Stopping video processor...")
        self.is_running = False
        
        # Wait for threads to finish
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=timeout)
        
        if self._processing_thread and self._processing_thread.is_alive():
            self._processing_thread.join(timeout=timeout)
        
        # Clean up
        if self._video_capture:
            self._video_capture.release()
            self._video_capture = None
        
        # Clear queue
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.task_done()
            except Empty:
                break
        
        # Shutdown executor
        self._executor.shutdown(wait=True)
        
        logger.info("Video processor stopped")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get processing statistics.
        
        Returns:
            Dictionary containing processing statistics
        """
        stats = self.stats.copy()
        # Add tracker statistics
        tracker_stats = self.tracker.get_stats()
        stats.update({
            f"tracker_{key}": value 
            for key, value in tracker_stats.items()
        })
        return stats
    
    def is_alive(self) -> bool:
        """
        Check if processor is running and threads are alive.
        
        Returns:
            True if processor is active
        """
        return (
            self.is_running and
            self._capture_thread and self._capture_thread.is_alive() and
            self._processing_thread and self._processing_thread.is_alive()
        )


def create_video_processor(
    source: str,
    fps_target: float = 15.0,
    confidence: float = 0.5
) -> VideoProcessor:
    """
    Factory function to create configured video processor.
    
    Args:
        source: Video source (file path, camera index, or URL)
        fps_target: Target FPS for processing
        confidence: YOLO detection confidence threshold
        
    Returns:
        Configured VideoProcessor instance
    """
    config = VideoStreamConfig(
        source=source,
        fps_target=fps_target,
        detection_confidence=confidence
    )
    
    return VideoProcessor(config)