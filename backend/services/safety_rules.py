"""
Railway safety rules engine for violation detection.

This module implements safety rules for railway crossing monitoring,
detecting violations when objects enter danger zones while barriers are down.
"""
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum
from dataclasses import dataclass

from pydantic import BaseModel, Field

from detection.yolo_detector import DetectionResult
from services.tracking import Track, TrackZone


class ViolationType(str, Enum):
    """Types of safety violations that can be detected."""
    BARRIER_VIOLATION = "barrier_violation"
    TRACK_INTRUSION = "track_intrusion" 
    UNAUTHORIZED_ACCESS = "unauthorized_access"


class AlertSeverity(str, Enum):
    """Alert severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Alert(BaseModel):
    """
    Safety alert data model.
    
    Attributes:
        alert_id: Unique alert identifier
        violation_type: Type of safety violation detected
        severity: Alert severity level
        track_id: Associated track identifier (if applicable)
        object_class: Object class that triggered alert
        position: Object position when alert was triggered [x, y]
        timestamp: Alert generation timestamp
        description: Human-readable alert description
        is_active: Whether alert is currently active
    """
    alert_id: str
    violation_type: ViolationType
    severity: AlertSeverity
    track_id: Optional[str] = None
    object_class: Optional[str] = None
    position: List[float] = Field(default_factory=list)
    timestamp: datetime
    description: str
    is_active: bool = True


@dataclass
class SafetyZone:
    """
    Defines a safety zone boundary for violation detection.
    
    Attributes:
        name: Zone identifier
        x1, y1: Top-left corner coordinates
        x2, y2: Bottom-right corner coordinates
        violation_type: Type of violation if object enters this zone
        severity: Severity level for violations in this zone
    """
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    violation_type: ViolationType
    severity: AlertSeverity
    
    def contains_point(self, x: float, y: float) -> bool:
        """
        Check if point is within this safety zone.
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            bool: True if point is inside zone
        """
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass 
class BarrierState:
    """
    Represents the current state of railway barriers.
    
    Attributes:
        is_down: Whether barriers are in down position
        confidence: Confidence level of barrier state detection
        position: Barrier center position [x, y]
        detection_time: When barrier state was last detected
    """
    is_down: bool
    confidence: float
    position: List[float]
    detection_time: datetime


class SafetyRulesEngine:
    """
    Railway safety rules engine for real-time violation detection.
    
    This engine processes object detections and tracks to identify
    safety violations at railway crossings, particularly when objects
    enter danger zones while barriers are down.
    """
    
    def __init__(
        self,
        barrier_down_threshold: float = 0.4,
        track_zone_margin: float = 20.0,
        alert_cooldown_seconds: float = 5.0,
        testing_mode: bool = True  # Allow alerts even when barriers are up for testing
    ):
        """
        Initialize safety rules engine.
        
        Args:
            barrier_down_threshold: Confidence threshold for barrier down detection
            track_zone_margin: Margin around track zones for violation detection
            alert_cooldown_seconds: Cooldown period between duplicate alerts
        """
        self.barrier_down_threshold = barrier_down_threshold
        self.track_zone_margin = track_zone_margin
        self.alert_cooldown_seconds = alert_cooldown_seconds
        
        # Safety zones configuration
        self.safety_zones: List[SafetyZone] = []
        
        # Current state
        self.current_barrier_state: Optional[BarrierState] = None
        self.active_alerts: Dict[str, Alert] = {}
        self.alert_history: List[Alert] = []
        self.next_alert_id = 1
        
        # Alert cooldown tracking
        self._alert_cooldowns: Dict[str, datetime] = {}
    
    def add_safety_zone(self, zone: SafetyZone) -> None:
        """
        Add a safety zone for violation monitoring.
        
        Args:
            zone: SafetyZone to add
        """
        self.safety_zones.append(zone)
    
    def _generate_alert_id(self) -> str:
        """
        Generate unique alert identifier.
        
        Returns:
            str: Unique alert ID
        """
        alert_id = f"alert_{self.next_alert_id:06d}"
        self.next_alert_id += 1
        return alert_id
    
    def _detect_barrier_state(self, detections: List[DetectionResult]) -> Optional[BarrierState]:
        """
        Detect barrier state from YOLO detections.
        
        Uses 'train' class detections to infer barrier position.
        Assumes barrier is down if train detection is present with high confidence.
        
        Args:
            detections: List of current detections
            
        Returns:
            BarrierState if barriers detected, None otherwise
        """
        # Look for train class detections (assuming class_name 'train')
        # For testing: also consider any large vehicle as potential barrier indicator
        train_detections = [
            d for d in detections
            if d.class_name.lower() in ['train', 'locomotive', 'railway', 'truck', 'bus']
            and d.confidence >= self.barrier_down_threshold
        ]
        
        if train_detections:
            # Use highest confidence train detection
            best_detection = max(train_detections, key=lambda x: x.confidence)
            
            return BarrierState(
                is_down=True,
                confidence=best_detection.confidence,
                position=best_detection.center_point.copy(),
                detection_time=datetime.now()
            )
        
        # No train detected - assume barrier is up
        return BarrierState(
            is_down=False,
            confidence=1.0,  # High confidence in "no train" state
            position=[],
            detection_time=datetime.now()
        )
    
    def _check_track_zone_violations(self, tracks: List[Track]) -> List[Alert]:
        """
        Check for track zone violations.
        
        Identifies objects in safety zones when barriers are down.
        
        Args:
            tracks: List of current active tracks
            
        Returns:
            List of generated alerts
        """
        alerts = []
        
        # Only check violations if barriers are down
        if not self.current_barrier_state or not self.current_barrier_state.is_down:
            return alerts
        
        current_time = datetime.now()
        
        for track in tracks:
            if len(track.current_position) != 2:
                continue  # Skip tracks without valid position
            
            x, y = track.current_position
            
            # Check each safety zone
            for zone in self.safety_zones:
                if zone.contains_point(x, y):
                    # Check alert cooldown to avoid spam
                    cooldown_key = f"{track.track_id}_{zone.name}"
                    last_alert = self._alert_cooldowns.get(cooldown_key)
                    
                    if (last_alert and 
                        (current_time - last_alert).total_seconds() < self.alert_cooldown_seconds):
                        continue  # Still in cooldown period
                    
                    # Generate new alert
                    alert = Alert(
                        alert_id=self._generate_alert_id(),
                        violation_type=zone.violation_type,
                        severity=zone.severity,
                        track_id=track.track_id,
                        object_class=track.class_name,
                        position=track.current_position.copy(),
                        timestamp=current_time,
                        description=(
                            f"{track.class_name} (track {track.track_id}) "
                            f"detected in {zone.name} while barriers are down"
                        ),
                        is_active=True
                    )
                    
                    alerts.append(alert)
                    
                    # Update cooldown
                    self._alert_cooldowns[cooldown_key] = current_time
        
        return alerts
    
    def process_frame(
        self, 
        detections: List[DetectionResult], 
        tracks: List[Track]
    ) -> List[Alert]:
        """
        Process current frame for safety violations.
        
        Args:
            detections: Current frame detections from YOLO
            tracks: Current active tracks
            
        Returns:
            List of new alerts generated
        """
        # Update barrier state
        self.current_barrier_state = self._detect_barrier_state(detections)
        
        # Check for track zone violations
        new_alerts = self._check_track_zone_violations(tracks)
        
        # Add alerts to active alerts and history
        for alert in new_alerts:
            self.active_alerts[alert.alert_id] = alert
            self.alert_history.append(alert)
        
        # Keep alert history manageable (last 1000 alerts)
        if len(self.alert_history) > 1000:
            self.alert_history = self.alert_history[-1000:]
        
        return new_alerts
    
    def get_active_alerts(self) -> List[Alert]:
        """
        Get currently active alerts.
        
        Returns:
            List of active alerts
        """
        return list(self.active_alerts.values())
    
    def dismiss_alert(self, alert_id: str) -> bool:
        """
        Dismiss an active alert.
        
        Args:
            alert_id: Alert ID to dismiss
            
        Returns:
            bool: True if alert was dismissed, False if not found
        """
        if alert_id in self.active_alerts:
            alert = self.active_alerts[alert_id]
            alert.is_active = False
            del self.active_alerts[alert_id]
            return True
        return False
    
    def get_barrier_state(self) -> Optional[BarrierState]:
        """
        Get current barrier state.
        
        Returns:
            Current barrier state if available
        """
        return self.current_barrier_state
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get safety rules engine statistics.
        
        Returns:
            Dictionary containing engine statistics
        """
        return {
            "active_alerts": len(self.active_alerts),
            "total_alerts_generated": len(self.alert_history),
            "safety_zones_configured": len(self.safety_zones),
            "barrier_state": {
                "is_down": self.current_barrier_state.is_down if self.current_barrier_state else None,
                "confidence": self.current_barrier_state.confidence if self.current_barrier_state else None
            },
            "alert_cooldown_seconds": self.alert_cooldown_seconds
        }


def create_default_safety_zones() -> List[SafetyZone]:
    """
    Create default safety zones for railway crossing monitoring.
    
    Returns:
        List of default safety zones
    """
    return [
        SafetyZone(
            name="track_danger_zone",
            x1=200.0,
            y1=200.0, 
            x2=400.0,
            y2=300.0,
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.CRITICAL
        ),
        SafetyZone(
            name="approach_zone",
            x1=150.0,
            y1=150.0,
            x2=450.0, 
            y2=350.0,
            violation_type=ViolationType.TRACK_INTRUSION,
            severity=AlertSeverity.HIGH
        )
    ]