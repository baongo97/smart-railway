"""
Unit tests for WebSocket alert broadcasting functionality.
"""
import asyncio
import json
from datetime import datetime
from unittest.mock import Mock, AsyncMock, patch
import pytest

from api.websocket import (
    WebSocketMessage,
    ConnectionManager,
    AlertManager,
    get_alert_manager,
    alert_manager
)
from services.safety_rules import Alert, ViolationType, AlertSeverity


class TestWebSocketMessage:
    """Test WebSocket message data model."""
    
    def test_websocket_message_creation(self):
        """Test WebSocket message creation and serialization."""
        timestamp = datetime.now()
        message = WebSocketMessage(
            type="alert",
            data={"test": "data"},
            timestamp=timestamp
        )
        
        assert message.type == "alert"
        assert message.data == {"test": "data"}
        assert message.timestamp == timestamp
        
        # Test JSON serialization
        json_data = message.json()
        assert isinstance(json_data, str)
        parsed = json.loads(json_data)
        assert parsed["type"] == "alert"
        assert parsed["data"]["test"] == "data"


class TestConnectionManager:
    """Test WebSocket connection management."""
    
    @pytest.fixture
    def connection_manager(self):
        """Create ConnectionManager instance for testing."""
        return ConnectionManager()
    
    @pytest.fixture
    def mock_websocket(self):
        """Create mock WebSocket connection."""
        websocket = Mock()
        websocket.accept = AsyncMock()
        websocket.send_text = AsyncMock()
        return websocket
    
    @pytest.mark.asyncio
    async def test_connect_websocket(self, connection_manager, mock_websocket):
        """Test WebSocket connection registration."""
        assert len(connection_manager.active_connections) == 0
        
        await connection_manager.connect(mock_websocket)
        
        mock_websocket.accept.assert_called_once()
        assert len(connection_manager.active_connections) == 1
        assert mock_websocket in connection_manager.active_connections
    
    def test_disconnect_websocket(self, connection_manager, mock_websocket):
        """Test WebSocket disconnection."""
        # Add connection manually
        connection_manager.active_connections.add(mock_websocket)
        assert len(connection_manager.active_connections) == 1
        
        connection_manager.disconnect(mock_websocket)
        
        assert len(connection_manager.active_connections) == 0
        assert mock_websocket not in connection_manager.active_connections
    
    def test_disconnect_nonexistent_websocket(self, connection_manager, mock_websocket):
        """Test disconnecting a non-existent WebSocket (should not error)."""
        assert len(connection_manager.active_connections) == 0
        
        # Should not raise an error
        connection_manager.disconnect(mock_websocket)
        
        assert len(connection_manager.active_connections) == 0
    
    @pytest.mark.asyncio
    async def test_send_personal_message(self, connection_manager, mock_websocket):
        """Test sending message to specific WebSocket."""
        message = "test message"
        
        await connection_manager.send_personal_message(message, mock_websocket)
        
        mock_websocket.send_text.assert_called_once_with(message)
    
    @pytest.mark.asyncio
    async def test_send_personal_message_error(self, connection_manager, mock_websocket):
        """Test handling error when sending personal message."""
        mock_websocket.send_text.side_effect = Exception("Connection error")
        connection_manager.active_connections.add(mock_websocket)
        
        await connection_manager.send_personal_message("test", mock_websocket)
        
        # Should remove failed connection
        assert mock_websocket not in connection_manager.active_connections
    
    @pytest.mark.asyncio
    async def test_broadcast_message(self, connection_manager):
        """Test broadcasting message to all connections."""
        # Create multiple mock WebSockets
        websocket1 = Mock()
        websocket1.send_text = AsyncMock()
        websocket2 = Mock()
        websocket2.send_text = AsyncMock()
        
        connection_manager.active_connections.add(websocket1)
        connection_manager.active_connections.add(websocket2)
        
        message = "broadcast test"
        await connection_manager.broadcast_message(message)
        
        websocket1.send_text.assert_called_once_with(message)
        websocket2.send_text.assert_called_once_with(message)
    
    @pytest.mark.asyncio
    async def test_broadcast_message_no_connections(self, connection_manager):
        """Test broadcasting with no active connections."""
        # Should not raise error
        await connection_manager.broadcast_message("test message")
        
        assert len(connection_manager.active_connections) == 0
    
    @pytest.mark.asyncio
    async def test_broadcast_message_with_failed_connection(self, connection_manager):
        """Test broadcasting with one failed connection."""
        working_websocket = Mock()
        working_websocket.send_text = AsyncMock()
        
        failing_websocket = Mock()
        failing_websocket.send_text = AsyncMock(side_effect=Exception("Connection failed"))
        
        connection_manager.active_connections.add(working_websocket)
        connection_manager.active_connections.add(failing_websocket)
        
        await connection_manager.broadcast_message("test message")
        
        # Working connection should receive message
        working_websocket.send_text.assert_called_once()
        
        # Failed connection should be removed
        assert failing_websocket not in connection_manager.active_connections
        assert working_websocket in connection_manager.active_connections
    
    def test_get_connection_count(self, connection_manager):
        """Test getting connection count."""
        assert connection_manager.get_connection_count() == 0
        
        mock_ws1 = Mock()
        mock_ws2 = Mock()
        
        connection_manager.active_connections.add(mock_ws1)
        assert connection_manager.get_connection_count() == 1
        
        connection_manager.active_connections.add(mock_ws2)
        assert connection_manager.get_connection_count() == 2


class TestAlertManager:
    """Test alert manager functionality."""
    
    @pytest.fixture
    def alert_manager(self):
        """Create AlertManager instance for testing."""
        return AlertManager(max_history=5)  # Small history for testing
    
    @pytest.fixture
    def sample_alert(self):
        """Create sample alert for testing."""
        return Alert(
            alert_id="test_001",
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.CRITICAL,
            track_id="track_123",
            object_class="person",
            position=[100.0, 200.0],
            timestamp=datetime.now(),
            description="Test alert",
            is_active=True
        )
    
    def test_alert_manager_initialization(self, alert_manager):
        """Test alert manager initialization."""
        assert alert_manager.max_history == 5
        assert len(alert_manager.alert_history) == 0
        assert isinstance(alert_manager.connection_manager, ConnectionManager)
    
    @pytest.mark.asyncio
    async def test_add_single_alert(self, alert_manager, sample_alert):
        """Test adding single alert."""
        with patch.object(alert_manager.connection_manager, 'broadcast_message', new_callable=AsyncMock) as mock_broadcast:
            await alert_manager.add_alert(sample_alert)
            
            # Check alert was added to history
            assert len(alert_manager.alert_history) == 1
            assert alert_manager.alert_history[0] == sample_alert
            
            # Check broadcast was called
            mock_broadcast.assert_called_once()
            
            # Verify broadcast message format
            broadcast_call = mock_broadcast.call_args[0][0]
            message_data = json.loads(broadcast_call)
            assert message_data["type"] == "alert"
            assert message_data["data"]["alert_id"] == "test_001"
    
    @pytest.mark.asyncio
    async def test_add_multiple_alerts(self, alert_manager):
        """Test adding multiple alerts at once."""
        alerts = []
        for i in range(3):
            alert = Alert(
                alert_id=f"test_{i:03d}",
                violation_type=ViolationType.TRACK_INTRUSION,
                severity=AlertSeverity.HIGH,
                timestamp=datetime.now(),
                description=f"Test alert {i}",
                is_active=True
            )
            alerts.append(alert)
        
        with patch.object(alert_manager.connection_manager, 'broadcast_message', new_callable=AsyncMock) as mock_broadcast:
            await alert_manager.add_alerts(alerts)
            
            # Check alerts were added to history
            assert len(alert_manager.alert_history) == 3
            
            # Check broadcast was called for each alert
            assert mock_broadcast.call_count == 3
    
    @pytest.mark.asyncio
    async def test_add_empty_alerts_list(self, alert_manager):
        """Test adding empty alerts list."""
        with patch.object(alert_manager.connection_manager, 'broadcast_message', new_callable=AsyncMock) as mock_broadcast:
            await alert_manager.add_alerts([])
            
            # Should not add anything or broadcast
            assert len(alert_manager.alert_history) == 0
            mock_broadcast.assert_not_called()
    
    def test_alert_history_max_size(self, alert_manager):
        """Test alert history respects maximum size."""
        alerts = []
        for i in range(10):  # Add more than max_history (5)
            alert = Alert(
                alert_id=f"test_{i:03d}",
                violation_type=ViolationType.TRACK_INTRUSION,
                severity=AlertSeverity.HIGH,
                timestamp=datetime.now(),
                description=f"Test alert {i}",
                is_active=True
            )
            alerts.append(alert)
        
        # Manually add to history to avoid async complications
        for alert in alerts:
            alert_manager.alert_history.append(alert)
        
        # Should only keep last 5 alerts due to maxlen=5
        assert len(alert_manager.alert_history) == 5
        assert alert_manager.alert_history[0].alert_id == "test_005"
        assert alert_manager.alert_history[4].alert_id == "test_009"
    
    def test_get_alert_history(self, alert_manager, sample_alert):
        """Test getting alert history."""
        # Manually add alert to history
        alert_manager.alert_history.append(sample_alert)
        
        history = alert_manager.get_alert_history()
        
        assert len(history) == 1
        assert history[0] == sample_alert
        assert isinstance(history, list)  # Should return a copy, not the deque
    
    @pytest.mark.asyncio
    async def test_send_status_update(self, alert_manager):
        """Test sending status update."""
        status_data = {"system_status": "operational", "timestamp": "2024-01-01T12:00:00"}
        
        with patch.object(alert_manager.connection_manager, 'broadcast_message', new_callable=AsyncMock) as mock_broadcast:
            await alert_manager.send_status_update(status_data)
            
            mock_broadcast.assert_called_once()
            
            # Verify broadcast message format
            broadcast_call = mock_broadcast.call_args[0][0]
            message_data = json.loads(broadcast_call)
            assert message_data["type"] == "status"
            assert message_data["data"]["system_status"] == "operational"
    
    def test_get_stats(self, alert_manager, sample_alert):
        """Test getting alert manager statistics."""
        # Add sample alert
        alert_manager.alert_history.append(sample_alert)
        
        stats = alert_manager.get_stats()
        
        assert stats["total_alerts_in_history"] == 1
        assert stats["max_history_size"] == 5
        assert stats["active_connections"] == 0
        assert stats["latest_alert"]["alert_id"] == "test_001"
    
    def test_get_stats_empty_history(self, alert_manager):
        """Test getting statistics with empty alert history."""
        stats = alert_manager.get_stats()
        
        assert stats["total_alerts_in_history"] == 0
        assert stats["max_history_size"] == 5
        assert stats["active_connections"] == 0
        assert stats["latest_alert"] is None


class TestGlobalAlertManager:
    """Test global alert manager instance."""
    
    def test_get_alert_manager_returns_global_instance(self):
        """Test that get_alert_manager returns the global instance."""
        manager1 = get_alert_manager()
        manager2 = get_alert_manager()
        
        assert manager1 is manager2  # Should be same instance
        assert manager1 is alert_manager  # Should be the global instance
    
    def test_global_alert_manager_configuration(self):
        """Test global alert manager has correct configuration."""
        manager = get_alert_manager()
        
        assert manager.max_history == 100  # As defined in websocket.py
        assert isinstance(manager.connection_manager, ConnectionManager)




if __name__ == "__main__":
    pytest.main([__file__])