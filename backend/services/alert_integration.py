"""
Alert integration service for railway surveillance.

This module provides the integration layer between video processing,
safety rules engine, and WebSocket alert broadcasting.
"""
import asyncio
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime

from services.video_processor import FrameData
from services.safety_rules import SafetyRulesEngine, Alert, create_default_safety_zones
from api.websocket import get_alert_manager

logger = logging.getLogger(__name__)


class AlertIntegrationService:
    """
    Integration service for real-time alert processing.
    
    Connects video processing pipeline with safety rules engine
    and WebSocket broadcasting for real-time railway surveillance alerts.
    
    Attributes:
        safety_engine: Safety rules engine instance
        alert_manager: WebSocket alert manager instance
        is_enabled: Whether alert processing is active
    """
    
    def __init__(
        self,
        safety_engine: Optional[SafetyRulesEngine] = None,
        enable_default_zones: bool = True
    ):
        """
        Initialize alert integration service.
        
        Args:
            safety_engine: Safety rules engine (creates default if None)
            enable_default_zones: Whether to add default safety zones
        """
        self.safety_engine = safety_engine or SafetyRulesEngine()
        self.alert_manager = get_alert_manager()
        self.is_enabled = True
        
        # Add default safety zones if requested
        if enable_default_zones:
            default_zones = create_default_safety_zones()
            for zone in default_zones:
                self.safety_engine.add_safety_zone(zone)
            logger.info(f"Added {len(default_zones)} default safety zones")
        
        # Statistics
        self.stats = {
            "frames_processed": 0,
            "alerts_generated": 0,
            "alerts_broadcasted": 0,
            "last_processing_time": 0.0,
            "average_processing_time": 0.0
        }
        
        # Processing time tracking
        self._processing_times = []
    
    async def process_frame_async(self, frame_data: FrameData) -> List[Alert]:
        """
        Process frame data asynchronously for safety violations.
        
        Args:
            frame_data: Frame data containing detections and tracks
            
        Returns:
            List of generated alerts
        """
        if not self.is_enabled:
            return []
        
        start_time = datetime.now()
        
        try:
            # Process frame through safety rules engine
            alerts = self.safety_engine.process_frame(
                detections=frame_data.detections,
                tracks=frame_data.tracks
            )
            
            # Broadcast alerts if any were generated
            if alerts:
                await self.alert_manager.add_alerts(alerts)
                self.stats["alerts_generated"] += len(alerts)
                self.stats["alerts_broadcasted"] += len(alerts)
                
                logger.info(f"Generated and broadcasted {len(alerts)} alerts from frame {frame_data.frame_id}")
            
            return alerts
            
        except Exception as e:
            logger.error(f"Error processing frame for alerts: {e}")
            return []
        
        finally:
            # Always update statistics, even on error
            processing_time = (datetime.now() - start_time).total_seconds()
            self._update_stats(processing_time)
    
    def process_frame_sync(self, frame_data: FrameData) -> List[Alert]:
        """
        Process frame data synchronously for safety violations.
        
        This is a synchronous wrapper around the async processing,
        used when called from non-async contexts like video processor callbacks.
        
        Args:
            frame_data: Frame data containing detections and tracks
            
        Returns:
            List of generated alerts
        """
        if not self.is_enabled:
            return []
        
        # Run the async processing in a new event loop if none exists
        try:
            # Try to get current event loop
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Loop is running, schedule the coroutine
                task = asyncio.create_task(self.process_frame_async(frame_data))
                return []  # Cannot wait for result in running loop
            else:
                # Loop not running, run until complete
                return loop.run_until_complete(self.process_frame_async(frame_data))
                
        except RuntimeError:
            # No event loop, create new one
            try:
                return asyncio.run(self.process_frame_async(frame_data))
            except Exception as e:
                logger.error(f"Failed to run async alert processing: {e}")
                return []
    
    def _update_stats(self, processing_time: float) -> None:
        """
        Update processing statistics.
        
        Args:
            processing_time: Processing time in seconds
        """
        self.stats["frames_processed"] += 1
        self.stats["last_processing_time"] = processing_time
        
        # Track average processing time (last 100 frames)
        self._processing_times.append(processing_time)
        if len(self._processing_times) > 100:
            self._processing_times.pop(0)
        
        self.stats["average_processing_time"] = (
            sum(self._processing_times) / len(self._processing_times)
        )
    
    def enable(self) -> None:
        """Enable alert processing."""
        self.is_enabled = True
        logger.info("Alert processing enabled")
    
    def disable(self) -> None:
        """Disable alert processing."""
        self.is_enabled = False
        logger.info("Alert processing disabled")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get alert integration statistics.
        
        Returns:
            Dictionary containing processing and alert statistics
        """
        return {
            **self.stats,
            "is_enabled": self.is_enabled,
            "safety_engine_stats": self.safety_engine.get_stats(),
            "alert_manager_stats": self.alert_manager.get_stats()
        }
    
    def get_current_alerts(self) -> List[Alert]:
        """
        Get currently active alerts.
        
        Returns:
            List of active alerts from safety engine
        """
        return self.safety_engine.get_active_alerts()
    
    def dismiss_alert(self, alert_id: str) -> bool:
        """
        Dismiss an active alert.
        
        Args:
            alert_id: Alert ID to dismiss
            
        Returns:
            True if alert was dismissed successfully
        """
        return self.safety_engine.dismiss_alert(alert_id)
    
    async def send_status_update(self, additional_data: Optional[Dict[str, Any]] = None) -> None:
        """
        Send status update to connected WebSocket clients.
        
        Args:
            additional_data: Additional data to include in status update
        """
        status_data = {
            "timestamp": datetime.now().isoformat(),
            "integration_stats": self.get_stats(),
            "active_alerts_count": len(self.get_current_alerts()),
            "barrier_state": self.safety_engine.get_barrier_state().is_down if self.safety_engine.get_barrier_state() else None
        }
        
        if additional_data:
            status_data.update(additional_data)
        
        await self.alert_manager.send_status_update(status_data)


# Global integration service instance
_alert_integration_service: Optional[AlertIntegrationService] = None


def get_alert_integration_service() -> AlertIntegrationService:
    """
    Get or create global alert integration service instance.
    
    Returns:
        Global AlertIntegrationService instance
    """
    global _alert_integration_service
    if _alert_integration_service is None:
        _alert_integration_service = AlertIntegrationService()
        logger.info("Created global alert integration service")
    return _alert_integration_service


def create_detection_callback() -> callable:
    """
    Create a detection callback function for video processor integration.
    
    Returns:
        Callback function that processes frames for alerts
    """
    integration_service = get_alert_integration_service()
    
    def detection_callback(frame_data: FrameData) -> None:
        """
        Detection callback for video processor.
        
        Processes frame data through safety rules and generates alerts.
        
        Args:
            frame_data: Frame data from video processor
        """
        try:
            # Process frame for safety violations
            alerts = integration_service.process_frame_sync(frame_data)
            
            # Log processing results
            if alerts:
                logger.debug(f"Frame {frame_data.frame_id}: Generated {len(alerts)} alerts")
            
        except Exception as e:
            logger.error(f"Detection callback error: {e}")
    
    return detection_callback