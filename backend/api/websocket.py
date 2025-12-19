"""
WebSocket connections for real-time communication.

Provides WebSocket endpoints for real-time alert broadcasting
and client connection management for railway surveillance.
"""
import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Set
from collections import deque
from threading import Lock
import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from services.safety_rules import Alert

logger = logging.getLogger(__name__)
router = APIRouter()


class WebSocketMessage(BaseModel):
    """
    WebSocket message data model.
    
    Attributes:
        type: Message type (alert, status, etc.)
        data: Message payload
        timestamp: Message timestamp
    """
    type: str
    data: Dict[str, Any]
    timestamp: datetime


class ConnectionManager:
    """
    Manages WebSocket connections and broadcasting.
    
    Handles client connection/disconnection and message broadcasting
    to all connected clients.
    """
    
    def __init__(self):
        """
        Initialize connection manager.
        """
        self.active_connections: Set[WebSocket] = set()
        self._lock = Lock()
    
    async def connect(self, websocket: WebSocket) -> None:
        """
        Accept and register a new WebSocket connection.
        
        Args:
            websocket: WebSocket connection to register
        """
        await websocket.accept()
        with self._lock:
            self.active_connections.add(websocket)
        logger.info(f"Client connected. Total connections: {len(self.active_connections)}")
    
    def disconnect(self, websocket: WebSocket) -> None:
        """
        Remove a WebSocket connection.
        
        Args:
            websocket: WebSocket connection to remove
        """
        with self._lock:
            self.active_connections.discard(websocket)
        logger.info(f"Client disconnected. Total connections: {len(self.active_connections)}")
    
    async def send_personal_message(self, message: str, websocket: WebSocket) -> None:
        """
        Send a message to a specific WebSocket connection.
        
        Args:
            message: Message to send
            websocket: Target WebSocket connection
        """
        try:
            await websocket.send_text(message)
        except Exception as e:
            logger.error(f"Failed to send personal message: {e}")
            self.disconnect(websocket)
    
    async def broadcast_message(self, message: str) -> None:
        """
        Broadcast a message to all connected clients.
        
        Args:
            message: Message to broadcast
        """
        if not self.active_connections:
            return
        
        # Create a copy to avoid modification during iteration
        connections_copy = list(self.active_connections)
        disconnected = []
        
        for connection in connections_copy:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.warning(f"Failed to send message to client: {e}")
                disconnected.append(connection)
        
        # Remove disconnected clients
        for connection in disconnected:
            self.disconnect(connection)
    
    def get_connection_count(self) -> int:
        """
        Get the number of active connections.
        
        Returns:
            Number of active WebSocket connections
        """
        return len(self.active_connections)


class AlertManager:
    """
    Manages alert queue and broadcasting for WebSocket clients.
    
    Provides in-memory alert storage with configurable retention
    and broadcasting functionality.
    """
    
    def __init__(self, max_history: int = 100):
        """
        Initialize alert manager.
        
        Args:
            max_history: Maximum number of alerts to keep in history
        """
        self.max_history = max_history
        self.alert_history: deque = deque(maxlen=max_history)
        self.connection_manager = ConnectionManager()
        self._lock = Lock()
    
    async def add_alert(self, alert: Alert) -> None:
        """
        Add a new alert and broadcast to connected clients.
        
        Args:
            alert: Alert to add and broadcast
        """
        with self._lock:
            self.alert_history.append(alert)
        
        # Create WebSocket message
        message = WebSocketMessage(
            type="alert",
            data=alert.dict(),
            timestamp=datetime.now()
        )
        
        # Broadcast to all connected clients
        await self.connection_manager.broadcast_message(message.json())
        
        logger.info(f"Alert broadcasted: {alert.alert_id} - {alert.violation_type}")
    
    async def add_alerts(self, alerts: List[Alert]) -> None:
        """
        Add multiple alerts and broadcast to connected clients.
        
        Args:
            alerts: List of alerts to add and broadcast
        """
        if not alerts:
            return
        
        with self._lock:
            self.alert_history.extend(alerts)
        
        # Broadcast each alert individually for better client handling
        for alert in alerts:
            message = WebSocketMessage(
                type="alert",
                data=alert.dict(),
                timestamp=datetime.now()
            )
            await self.connection_manager.broadcast_message(message.json())
        
        logger.info(f"Broadcasted {len(alerts)} alerts to connected clients")
    
    def get_alert_history(self) -> List[Alert]:
        """
        Get alert history.
        
        Returns:
            List of alerts in chronological order
        """
        with self._lock:
            return list(self.alert_history)
    
    async def send_status_update(self, status_data: Dict[str, Any]) -> None:
        """
        Send status update to connected clients.
        
        Args:
            status_data: Status information to broadcast
        """
        message = WebSocketMessage(
            type="status",
            data=status_data,
            timestamp=datetime.now()
        )
        
        await self.connection_manager.broadcast_message(message.json())
        logger.debug("Status update broadcasted to clients")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get alert manager statistics.
        
        Returns:
            Dictionary containing alert manager statistics
        """
        return {
            "total_alerts_in_history": len(self.alert_history),
            "max_history_size": self.max_history,
            "active_connections": self.connection_manager.get_connection_count(),
            "latest_alert": self.alert_history[-1].dict() if self.alert_history else None
        }


# Global alert manager instance
alert_manager = AlertManager(max_history=100)


@router.websocket("/alerts")
async def websocket_alerts(websocket: WebSocket):
    """
    WebSocket endpoint for real-time alert notifications.
    
    Clients connect to receive real-time alerts from the safety rules engine.
    Also sends recent alert history upon connection.
    
    Args:
        websocket: WebSocket connection
    """
    await alert_manager.connection_manager.connect(websocket)
    
    try:
        # Send recent alert history to newly connected client
        history = alert_manager.get_alert_history()
        if history:
            history_message = WebSocketMessage(
                type="history",
                data={"alerts": [alert.dict() for alert in history[-10:]]},  # Last 10 alerts
                timestamp=datetime.now()
            )
            await websocket.send_text(history_message.json())
        
        # Send connection status
        status_message = WebSocketMessage(
            type="connection_status",
            data={"status": "connected", "message": "Successfully connected to alert stream"},
            timestamp=datetime.now()
        )
        await websocket.send_text(status_message.json())
        
        # Keep connection alive and handle client messages
        while True:
            # Wait for client messages (ping, etc.)
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                
                # Handle client ping messages
                if data == "ping":
                    pong_message = WebSocketMessage(
                        type="pong",
                        data={"timestamp": datetime.now().isoformat()},
                        timestamp=datetime.now()
                    )
                    await websocket.send_text(pong_message.json())
            
            except asyncio.TimeoutError:
                # Send keepalive ping to client
                ping_message = WebSocketMessage(
                    type="ping",
                    data={"timestamp": datetime.now().isoformat()},
                    timestamp=datetime.now()
                )
                await websocket.send_text(ping_message.json())
            
    except WebSocketDisconnect:
        alert_manager.connection_manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        alert_manager.connection_manager.disconnect(websocket)


# Helper function to get alert manager instance
def get_alert_manager() -> AlertManager:
    """
    Get the global alert manager instance.
    
    Returns:
        Global AlertManager instance
    """
    return alert_manager