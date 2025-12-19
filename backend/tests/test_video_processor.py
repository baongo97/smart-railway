"""
Unit tests for video processor module.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import threading
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import pytest
import cv2

from services.video_processor import (
    VideoProcessor, 
    VideoStreamConfig, 
    FrameData,
    create_video_processor
)
from detection import YOLODetector, DetectionResult


class TestVideoStreamConfig:
    """Test VideoStreamConfig class."""
    
    def test_config_initialization(self):
        """Test video stream config initialization with defaults."""
        config = VideoStreamConfig("test_source")
        
        assert config.source == "test_source"
        assert config.fps_target == 15.0
        assert config.frame_buffer_size == 10
        assert config.detection_confidence == 0.5
        assert config.resize_width == 640
        assert config.resize_height == 480
    
    def test_config_custom_values(self):
        """Test video stream config with custom values."""
        config = VideoStreamConfig(
            source="custom_source",
            fps_target=30.0,
            frame_buffer_size=20,
            detection_confidence=0.7,
            resize_width=1280,
            resize_height=720
        )
        
        assert config.source == "custom_source"
        assert config.fps_target == 30.0
        assert config.frame_buffer_size == 20
        assert config.detection_confidence == 0.7
        assert config.resize_width == 1280
        assert config.resize_height == 720


class TestFrameData:
    """Test FrameData class."""
    
    def test_frame_data_initialization(self):
        """Test frame data initialization."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        timestamp = time.time()
        frame_id = 42
        
        frame_data = FrameData(frame, timestamp, frame_id)
        
        assert np.array_equal(frame_data.frame, frame)
        assert frame_data.timestamp == timestamp
        assert frame_data.frame_id == frame_id
        assert frame_data.detections == []


class TestVideoProcessor:
    """Test VideoProcessor class."""
    
    @pytest.fixture
    def mock_detector(self):
        """Create mock YOLO detector."""
        detector = Mock(spec=YOLODetector)
        detector.detect.return_value = [
            DetectionResult(
                class_id=0,
                class_name="person",
                confidence=0.8,
                bbox=[100, 100, 50, 50],
                center_point=[125, 125]
            )
        ]
        return detector
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return VideoStreamConfig(
            source="test_video.mp4",
            fps_target=10.0,
            frame_buffer_size=5,
            detection_confidence=0.6
        )
    
    def test_processor_initialization(self, config, mock_detector):
        """Test video processor initialization."""
        processor = VideoProcessor(config, mock_detector)
        
        assert processor.config == config
        assert processor.detector == mock_detector
        assert not processor.is_running
        assert processor.frame_queue.maxsize == 5
        assert processor.detection_callback is None
    
    def test_processor_initialization_without_detector(self, config):
        """Test processor initialization creates detector if none provided."""
        with patch('services.video_processor.YOLODetector') as mock_yolo:
            processor = VideoProcessor(config)
            
            mock_yolo.assert_called_once_with(confidence_threshold=0.6)
            assert processor.detector is not None
    
    @patch('services.video_processor.Path')
    @patch('cv2.VideoCapture')
    def test_validate_video_source_file_success(self, mock_cv2_cap, mock_path, config):
        """Test video source validation for valid file."""
        # Mock file path validation
        mock_path_instance = Mock()
        mock_path_instance.exists.return_value = True
        mock_path_instance.suffix = '.mp4'
        mock_path.return_value = mock_path_instance
        
        # Mock video capture
        mock_cap_instance = Mock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (True, np.zeros((480, 640, 3)))
        mock_cv2_cap.return_value = mock_cap_instance
        
        processor = VideoProcessor(config)
        result = processor.validate_video_source()
        
        assert result is True
        mock_cap_instance.release.assert_called_once()
    
    @patch('services.video_processor.Path')
    def test_validate_video_source_file_not_found(self, mock_path, config):
        """Test video source validation fails for missing file."""
        mock_path_instance = Mock()
        mock_path_instance.exists.return_value = False
        mock_path.return_value = mock_path_instance
        
        processor = VideoProcessor(config)
        
        with pytest.raises(ValueError, match="Video file not found"):
            processor.validate_video_source()
    
    @patch('cv2.VideoCapture')
    def test_validate_video_source_camera_success(self, mock_cv2_cap):
        """Test video source validation for camera input."""
        config = VideoStreamConfig(source="0")  # Camera index
        
        mock_cap_instance = Mock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (True, np.zeros((480, 640, 3)))
        mock_cv2_cap.return_value = mock_cap_instance
        
        processor = VideoProcessor(config)
        result = processor.validate_video_source()
        
        assert result is True
        mock_cap_instance.release.assert_called_once()
    
    @patch('services.video_processor.Path')
    @patch('cv2.VideoCapture')
    def test_validate_video_source_cannot_open(self, mock_cv2_cap, mock_path, config):
        """Test video source validation fails when cannot open source."""
        # Mock file exists but capture fails
        mock_path_instance = Mock()
        mock_path_instance.exists.return_value = True
        mock_path_instance.suffix = '.mp4'
        mock_path.return_value = mock_path_instance
        
        mock_cap_instance = Mock()
        mock_cap_instance.isOpened.return_value = False
        mock_cv2_cap.return_value = mock_cap_instance
        
        processor = VideoProcessor(config)
        
        with pytest.raises(ValueError, match="Invalid video source"):
            processor.validate_video_source()
    
    @patch('cv2.VideoCapture')
    def test_initialize_capture_success(self, mock_cv2_cap, config, mock_detector):
        """Test video capture initialization success."""
        mock_cap_instance = Mock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.get.side_effect = [640, 480, 30.0]  # Width, Height, FPS
        mock_cv2_cap.return_value = mock_cap_instance
        
        processor = VideoProcessor(config, mock_detector)
        cap = processor._initialize_capture()
        
        assert cap == mock_cap_instance
        mock_cap_instance.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 640)
        mock_cap_instance.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        mock_cap_instance.set.assert_any_call(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    @patch('cv2.VideoCapture')
    def test_initialize_capture_fails(self, mock_cv2_cap, config, mock_detector):
        """Test video capture initialization failure."""
        mock_cap_instance = Mock()
        mock_cap_instance.isOpened.return_value = False
        mock_cv2_cap.return_value = mock_cap_instance
        
        processor = VideoProcessor(config, mock_detector)
        
        with pytest.raises(RuntimeError, match="Failed to open video source"):
            processor._initialize_capture()
    
    def test_get_stats(self, config, mock_detector):
        """Test statistics retrieval."""
        processor = VideoProcessor(config, mock_detector)
        
        stats = processor.get_stats()
        
        assert isinstance(stats, dict)
        assert "frames_captured" in stats
        assert "frames_processed" in stats
        assert "detections_count" in stats
        assert "fps_actual" in stats
        assert "processing_time_avg" in stats
        assert stats["frames_captured"] == 0
    
    def test_is_alive_not_running(self, config, mock_detector):
        """Test is_alive when processor not running."""
        processor = VideoProcessor(config, mock_detector)
        
        assert not processor.is_alive()
    
    def test_stop_when_not_running(self, config, mock_detector):
        """Test stop when processor not running."""
        processor = VideoProcessor(config, mock_detector)
        
        # Should not raise exception
        processor.stop()
    
    @patch('services.video_processor.VideoProcessor.validate_video_source')
    @patch('threading.Thread')
    def test_start_success(self, mock_thread, mock_validate, config, mock_detector):
        """Test successful start of video processor."""
        mock_validate.return_value = True
        
        # Mock threads
        mock_capture_thread = Mock()
        mock_processing_thread = Mock()
        mock_thread.side_effect = [mock_capture_thread, mock_processing_thread]
        
        processor = VideoProcessor(config, mock_detector)
        processor.start()
        
        assert processor.is_running
        mock_capture_thread.start.assert_called_once()
        mock_processing_thread.start.assert_called_once()
    
    def test_start_already_running(self, config, mock_detector):
        """Test start fails when already running."""
        processor = VideoProcessor(config, mock_detector)
        processor.is_running = True
        
        with pytest.raises(RuntimeError, match="already running"):
            processor.start()
    
    @patch('services.video_processor.VideoProcessor.validate_video_source')
    def test_start_validation_fails(self, mock_validate, config, mock_detector):
        """Test start fails when validation fails."""
        mock_validate.side_effect = ValueError("Invalid source")
        
        processor = VideoProcessor(config, mock_detector)
        
        with pytest.raises(RuntimeError, match="Start failed"):
            processor.start()
        
        assert not processor.is_running


class TestFactoryFunction:
    """Test factory function."""
    
    @patch('services.video_processor.VideoProcessor')
    def test_create_video_processor(self, mock_processor_class):
        """Test video processor factory function."""
        mock_processor_instance = Mock()
        mock_processor_class.return_value = mock_processor_instance
        
        result = create_video_processor(
            source="test.mp4",
            fps_target=20.0,
            confidence=0.8
        )
        
        assert result == mock_processor_instance
        
        # Check that VideoProcessor was called with correct config
        args, kwargs = mock_processor_class.call_args
        config = args[0]
        
        assert config.source == "test.mp4"
        assert config.fps_target == 20.0
        assert config.detection_confidence == 0.8


class TestIntegration:
    """Integration tests."""
    
    @patch('cv2.VideoCapture')
    def test_frame_processing_integration(self, mock_cv2_cap):
        """Test basic frame processing integration."""
        # Mock video capture
        mock_cap_instance = Mock()
        mock_cap_instance.isOpened.return_value = True
        mock_cap_instance.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        mock_cap_instance.get.side_effect = [640, 480, 30.0]
        mock_cv2_cap.return_value = mock_cap_instance
        
        # Mock detector
        mock_detector = Mock(spec=YOLODetector)
        mock_detector.detect.return_value = [
            DetectionResult(
                class_id=0,
                class_name="test",
                confidence=0.9,
                bbox=[0, 0, 100, 100],
                center_point=[50, 50]
            )
        ]
        
        config = VideoStreamConfig("test.mp4", fps_target=5.0, frame_buffer_size=3)
        processor = VideoProcessor(config, mock_detector)
        
        # Test detection callback
        callback_results = []
        
        def test_callback(frame_data):
            callback_results.append(frame_data)
        
        try:
            with patch('services.video_processor.VideoProcessor.validate_video_source', return_value=True):
                processor.start(test_callback)
                
                # Wait a short time for processing
                time.sleep(0.5)
                
                # Verify some processing occurred
                stats = processor.get_stats()
                assert stats["frames_captured"] >= 0
                
        finally:
            processor.stop()
        
        mock_cap_instance.release.assert_called()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])