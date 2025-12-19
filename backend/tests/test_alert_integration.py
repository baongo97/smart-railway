"""
Unit tests for alert integration service.
"""
import asyncio
from datetime import datetime
from unittest.mock import Mock, AsyncMock, patch
import pytest

from services.alert_integration import (
    AlertIntegrationService,
    get_alert_integration_service,
    create_detection_callback
)
from services.video_processor import FrameData
from services.safety_rules import (
    SafetyRulesEngine, Alert, ViolationType, AlertSeverity,
    SafetyZone, Track
)
from detection.yolo_detector import DetectionResult
import numpy as np


class TestAlertIntegrationService:
    """Test alert integration service functionality."""
    
    @pytest.fixture
    def mock_safety_engine(self):
        """Create mock safety rules engine."""
        engine = Mock(spec=SafetyRulesEngine)
        engine.process_frame.return_value = []
        engine.get_stats.return_value = {"test": "stats"}
        engine.get_active_alerts.return_value = []
        engine.dismiss_alert.return_value = True
        engine.get_barrier_state.return_value = None
        return engine
    
    @pytest.fixture
    def mock_alert_manager(self):
        """Create mock alert manager."""
        manager = Mock()
        manager.add_alerts = AsyncMock()
        manager.send_status_update = AsyncMock()
        manager.get_stats.return_value = {"alerts": "stats"}
        return manager
    
    @pytest.fixture
    def integration_service(self, mock_safety_engine):
        """Create alert integration service for testing."""
        with patch('services.alert_integration.get_alert_manager') as mock_get_manager:
            mock_alert_manager = Mock()
            mock_alert_manager.add_alerts = AsyncMock()
            mock_alert_manager.send_status_update = AsyncMock()
            mock_alert_manager.get_stats.return_value = {"mock": "stats"}
            mock_get_manager.return_value = mock_alert_manager
            
            service = AlertIntegrationService(
                safety_engine=mock_safety_engine,
                enable_default_zones=False
            )
            return service
    
    @pytest.fixture
    def sample_frame_data(self):
        """Create sample frame data for testing."""
        # Create sample frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_data = FrameData(frame=frame, timestamp=1234567890.0, frame_id=123)
        
        # Add sample detections
        detection = DetectionResult(
            class_id=0,
            class_name="person",
            confidence=0.8,
            bbox=[100.0, 100.0, 50.0, 100.0],
            center_point=[125.0, 150.0]
        )
        frame_data.detections = [detection]
        
        # Add sample tracks
        track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[125.0, 150.0],
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            confidence=0.8
        )
        frame_data.tracks = [track]
        
        return frame_data
    
    def test_initialization_with_defaults(self):
        """Test initialization with default parameters."""
        with patch('services.alert_integration.get_alert_manager') as mock_get_manager:
            mock_get_manager.return_value = Mock()
            
            service = AlertIntegrationService()
            
            assert isinstance(service.safety_engine, SafetyRulesEngine)
            assert service.is_enabled is True
            assert service.stats["frames_processed"] == 0
    
    def test_initialization_with_custom_engine(self, mock_safety_engine):
        """Test initialization with custom safety engine."""
        with patch('services.alert_integration.get_alert_manager') as mock_get_manager:
            mock_get_manager.return_value = Mock()
            
            service = AlertIntegrationService(
                safety_engine=mock_safety_engine,
                enable_default_zones=False
            )
            
            assert service.safety_engine is mock_safety_engine
    
    def test_initialization_with_default_zones(self):
        """Test initialization with default safety zones enabled."""
        with patch('services.alert_integration.get_alert_manager') as mock_get_manager:
            mock_get_manager.return_value = Mock()
            
            with patch('services.alert_integration.create_default_safety_zones') as mock_zones:
                mock_zone = Mock(spec=SafetyZone)
                mock_zones.return_value = [mock_zone]
                
                mock_engine = Mock(spec=SafetyRulesEngine)
                mock_engine.add_safety_zone = Mock()
                
                service = AlertIntegrationService(
                    safety_engine=mock_engine,
                    enable_default_zones=True
                )
                
                mock_engine.add_safety_zone.assert_called_once_with(mock_zone)
    
    @pytest.mark.asyncio
    async def test_process_frame_async_no_alerts(self, integration_service, sample_frame_data):
        """Test processing frame with no alerts generated."""
        integration_service.safety_engine.process_frame.return_value = []
        
        alerts = await integration_service.process_frame_async(sample_frame_data)
        
        assert alerts == []
        assert integration_service.stats["frames_processed"] == 1
        assert integration_service.stats["alerts_generated"] == 0
        
        # Verify safety engine was called
        integration_service.safety_engine.process_frame.assert_called_once_with(
            detections=sample_frame_data.detections,
            tracks=sample_frame_data.tracks
        )
    
    @pytest.mark.asyncio
    async def test_process_frame_async_with_alerts(self, integration_service, sample_frame_data):
        """Test processing frame with alerts generated."""
        # Create sample alert
        sample_alert = Alert(
            alert_id="test_001",
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.CRITICAL,
            timestamp=datetime.now(),
            description="Test alert",
            is_active=True
        )
        
        integration_service.safety_engine.process_frame.return_value = [sample_alert]
        
        alerts = await integration_service.process_frame_async(sample_frame_data)
        
        assert len(alerts) == 1
        assert alerts[0] == sample_alert
        assert integration_service.stats["alerts_generated"] == 1
        assert integration_service.stats["alerts_broadcasted"] == 1
        
        # Verify alert manager was called to broadcast
        integration_service.alert_manager.add_alerts.assert_called_once_with([sample_alert])
    
    @pytest.mark.asyncio
    async def test_process_frame_async_disabled(self, integration_service, sample_frame_data):
        """Test processing frame when service is disabled."""
        integration_service.disable()
        
        alerts = await integration_service.process_frame_async(sample_frame_data)
        
        assert alerts == []
        assert integration_service.stats["frames_processed"] == 0
        
        # Safety engine should not be called
        integration_service.safety_engine.process_frame.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_process_frame_async_error_handling(self, integration_service, sample_frame_data):
        """Test error handling in async frame processing."""
        integration_service.safety_engine.process_frame.side_effect = Exception("Test error")
        
        alerts = await integration_service.process_frame_async(sample_frame_data)
        
        assert alerts == []
        # Stats should still be updated despite error
        assert integration_service.stats["frames_processed"] == 1
    
    def test_process_frame_sync_new_event_loop(self, integration_service, sample_frame_data):
        """Test synchronous frame processing creating new event loop."""
        # Mock to simulate no existing event loop
        with patch('asyncio.get_event_loop', side_effect=RuntimeError("No event loop")):
            with patch('asyncio.run') as mock_run:
                mock_run.return_value = []
                
                alerts = integration_service.process_frame_sync(sample_frame_data)
                
                mock_run.assert_called_once()
    
    def test_enable_disable_functionality(self, integration_service):
        """Test enable/disable functionality."""
        assert integration_service.is_enabled is True
        
        integration_service.disable()
        assert integration_service.is_enabled is False
        
        integration_service.enable()
        assert integration_service.is_enabled is True
    
    def test_get_stats(self, integration_service):
        """Test getting comprehensive statistics."""
        stats = integration_service.get_stats()
        
        assert "frames_processed" in stats
        assert "alerts_generated" in stats
        assert "is_enabled" in stats
        assert "safety_engine_stats" in stats
        assert "alert_manager_stats" in stats
        assert stats["is_enabled"] is True
    
    def test_get_current_alerts(self, integration_service):
        """Test getting current active alerts."""
        sample_alert = Alert(
            alert_id="active_001",
            violation_type=ViolationType.TRACK_INTRUSION,
            severity=AlertSeverity.HIGH,
            timestamp=datetime.now(),
            description="Active alert",
            is_active=True
        )
        
        integration_service.safety_engine.get_active_alerts.return_value = [sample_alert]
        
        alerts = integration_service.get_current_alerts()
        
        assert len(alerts) == 1
        assert alerts[0] == sample_alert
    
    def test_dismiss_alert(self, integration_service):
        """Test dismissing an alert."""
        alert_id = "test_alert_123"
        integration_service.safety_engine.dismiss_alert.return_value = True
        
        result = integration_service.dismiss_alert(alert_id)
        
        assert result is True
        integration_service.safety_engine.dismiss_alert.assert_called_once_with(alert_id)
    
    @pytest.mark.asyncio
    async def test_send_status_update(self, integration_service):
        """Test sending status update."""
        additional_data = {"custom": "data"}
        
        await integration_service.send_status_update(additional_data)
        
        # Verify status update was sent
        integration_service.alert_manager.send_status_update.assert_called_once()
        
        # Check the data structure
        call_args = integration_service.alert_manager.send_status_update.call_args[0][0]
        assert "timestamp" in call_args
        assert "integration_stats" in call_args
        assert "active_alerts_count" in call_args
        assert "custom" in call_args
        assert call_args["custom"] == "data"
    
    @pytest.mark.asyncio
    async def test_send_status_update_no_additional_data(self, integration_service):
        """Test sending status update without additional data."""
        await integration_service.send_status_update()
        
        integration_service.alert_manager.send_status_update.assert_called_once()
        call_args = integration_service.alert_manager.send_status_update.call_args[0][0]
        
        # Should contain base status fields
        assert "timestamp" in call_args
        assert "integration_stats" in call_args
        assert "active_alerts_count" in call_args


class TestGlobalIntegrationService:
    """Test global alert integration service management."""
    
    def test_get_alert_integration_service_singleton(self):
        """Test that get_alert_integration_service returns singleton instance."""
        # Clear any existing global instance
        import services.alert_integration
        services.alert_integration._alert_integration_service = None
        
        with patch('services.alert_integration.get_alert_manager'):
            service1 = get_alert_integration_service()
            service2 = get_alert_integration_service()
            
            assert service1 is service2  # Should be the same instance
    
    def test_create_detection_callback(self):
        """Test creating detection callback function."""
        with patch('services.alert_integration.get_alert_integration_service') as mock_get_service:
            mock_service = Mock(spec=AlertIntegrationService)
            mock_service.process_frame_sync.return_value = []
            mock_get_service.return_value = mock_service
            
            callback = create_detection_callback()
            
            assert callable(callback)
            
            # Test calling the callback
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame_data = FrameData(frame=frame, timestamp=1234567890.0, frame_id=123)
            
            callback(frame_data)
            
            mock_service.process_frame_sync.assert_called_once_with(frame_data)
    
    def test_detection_callback_error_handling(self):
        """Test detection callback handles errors gracefully."""
        with patch('services.alert_integration.get_alert_integration_service') as mock_get_service:
            mock_service = Mock(spec=AlertIntegrationService)
            mock_service.process_frame_sync.side_effect = Exception("Test error")
            mock_get_service.return_value = mock_service
            
            callback = create_detection_callback()
            
            # Should not raise exception
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame_data = FrameData(frame=frame, timestamp=1234567890.0, frame_id=123)
            
            try:
                callback(frame_data)
            except Exception as e:
                pytest.fail(f"Callback should not raise exception, but got: {e}")


class TestStatisticsTracking:
    """Test statistics tracking functionality."""
    
    def test_update_stats_processing_time(self):
        """Test that processing time statistics are updated correctly."""
        with patch('services.alert_integration.get_alert_manager'):
            service = AlertIntegrationService(enable_default_zones=False)
            
            # Simulate processing times
            service._update_stats(0.1)
            service._update_stats(0.2)
            service._update_stats(0.3)
            
            stats = service.stats
            assert stats["frames_processed"] == 3
            assert stats["last_processing_time"] == 0.3
            assert abs(stats["average_processing_time"] - 0.2) < 0.001  # (0.1 + 0.2 + 0.3) / 3
    
    def test_processing_times_buffer_limit(self):
        """Test that processing times buffer respects size limit."""
        with patch('services.alert_integration.get_alert_manager'):
            service = AlertIntegrationService(enable_default_zones=False)
            
            # Add more than 100 processing times
            for i in range(150):
                service._update_stats(0.1)
            
            # Should only keep last 100
            assert len(service._processing_times) == 100
            assert service.stats["frames_processed"] == 150


if __name__ == "__main__":
    pytest.main([__file__])