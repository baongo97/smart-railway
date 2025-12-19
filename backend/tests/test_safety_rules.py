"""
Unit tests for railway safety rules engine.

Tests safety violation detection, alert generation, and barrier state detection.
"""
import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from services.safety_rules import (
    SafetyRulesEngine,
    Alert,
    ViolationType,
    AlertSeverity,
    SafetyZone,
    BarrierState,
    create_default_safety_zones
)
from detection.yolo_detector import DetectionResult
from services.tracking import Track


class TestAlert:
    """Test Alert data model."""
    
    def test_alert_creation(self):
        """Test creating an Alert instance."""
        alert = Alert(
            alert_id="test_001",
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.CRITICAL,
            track_id="track_001",
            object_class="person",
            position=[100.0, 200.0],
            timestamp=datetime.now(),
            description="Test violation",
            is_active=True
        )
        
        assert alert.alert_id == "test_001"
        assert alert.violation_type == ViolationType.BARRIER_VIOLATION
        assert alert.severity == AlertSeverity.CRITICAL
        assert alert.track_id == "track_001"
        assert alert.object_class == "person"
        assert alert.position == [100.0, 200.0]
        assert alert.is_active is True
    
    def test_alert_optional_fields(self):
        """Test Alert with optional fields."""
        alert = Alert(
            alert_id="test_002",
            violation_type=ViolationType.TRACK_INTRUSION,
            severity=AlertSeverity.HIGH,
            timestamp=datetime.now(),
            description="Test intrusion"
        )
        
        assert alert.track_id is None
        assert alert.object_class is None
        assert alert.position == []
        assert alert.is_active is True


class TestSafetyZone:
    """Test SafetyZone data class."""
    
    def test_safety_zone_creation(self):
        """Test creating a SafetyZone instance."""
        zone = SafetyZone(
            name="test_zone",
            x1=10.0,
            y1=20.0,
            x2=100.0,
            y2=200.0,
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.HIGH
        )
        
        assert zone.name == "test_zone"
        assert zone.x1 == 10.0
        assert zone.y1 == 20.0
        assert zone.x2 == 100.0
        assert zone.y2 == 200.0
    
    def test_contains_point_inside(self):
        """Test point inside safety zone."""
        zone = SafetyZone(
            name="test_zone",
            x1=0.0,
            y1=0.0,
            x2=100.0,
            y2=100.0,
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.HIGH
        )
        
        assert zone.contains_point(50.0, 50.0) is True
        assert zone.contains_point(0.0, 0.0) is True
        assert zone.contains_point(100.0, 100.0) is True
    
    def test_contains_point_outside(self):
        """Test point outside safety zone."""
        zone = SafetyZone(
            name="test_zone",
            x1=0.0,
            y1=0.0,
            x2=100.0,
            y2=100.0,
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.HIGH
        )
        
        assert zone.contains_point(-1.0, 50.0) is False
        assert zone.contains_point(50.0, -1.0) is False
        assert zone.contains_point(101.0, 50.0) is False
        assert zone.contains_point(50.0, 101.0) is False


class TestBarrierState:
    """Test BarrierState data class."""
    
    def test_barrier_state_creation(self):
        """Test creating a BarrierState instance."""
        state = BarrierState(
            is_down=True,
            confidence=0.95,
            position=[100.0, 200.0],
            detection_time=datetime.now()
        )
        
        assert state.is_down is True
        assert state.confidence == 0.95
        assert state.position == [100.0, 200.0]
        assert isinstance(state.detection_time, datetime)


class TestSafetyRulesEngine:
    """Test SafetyRulesEngine functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.engine = SafetyRulesEngine(
            barrier_down_threshold=0.7,
            track_zone_margin=20.0,
            alert_cooldown_seconds=1.0
        )
        
        # Add test safety zone
        test_zone = SafetyZone(
            name="test_danger_zone",
            x1=50.0,
            y1=50.0,
            x2=150.0,
            y2=150.0,
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.CRITICAL
        )
        self.engine.add_safety_zone(test_zone)
    
    def test_engine_initialization(self):
        """Test SafetyRulesEngine initialization."""
        assert self.engine.barrier_down_threshold == 0.7
        assert self.engine.track_zone_margin == 20.0
        assert self.engine.alert_cooldown_seconds == 1.0
        assert len(self.engine.safety_zones) == 1
        assert self.engine.current_barrier_state is None
        assert len(self.engine.active_alerts) == 0
    
    def test_add_safety_zone(self):
        """Test adding safety zones."""
        initial_count = len(self.engine.safety_zones)
        
        new_zone = SafetyZone(
            name="additional_zone",
            x1=200.0,
            y1=200.0,
            x2=300.0,
            y2=300.0,
            violation_type=ViolationType.TRACK_INTRUSION,
            severity=AlertSeverity.HIGH
        )
        
        self.engine.add_safety_zone(new_zone)
        assert len(self.engine.safety_zones) == initial_count + 1
    
    def test_generate_alert_id(self):
        """Test unique alert ID generation."""
        id1 = self.engine._generate_alert_id()
        id2 = self.engine._generate_alert_id()
        
        assert id1 != id2
        assert id1.startswith("alert_")
        assert id2.startswith("alert_")
    
    def test_detect_barrier_state_train_present(self):
        """Test barrier state detection with train present."""
        # Create mock train detection
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.9,
            bbox=[100.0, 100.0, 50.0, 20.0],
            center_point=[125.0, 110.0]
        )
        
        detections = [train_detection]
        barrier_state = self.engine._detect_barrier_state(detections)
        
        assert barrier_state is not None
        assert barrier_state.is_down is True
        assert barrier_state.confidence == 0.9
        assert barrier_state.position == [125.0, 110.0]
    
    def test_detect_barrier_state_no_train(self):
        """Test barrier state detection with no train."""
        # Create mock non-train detection
        car_detection = DetectionResult(
            class_id=2,
            class_name="car",
            confidence=0.8,
            bbox=[200.0, 200.0, 60.0, 40.0],
            center_point=[230.0, 220.0]
        )
        
        detections = [car_detection]
        barrier_state = self.engine._detect_barrier_state(detections)
        
        assert barrier_state is not None
        assert barrier_state.is_down is False
        assert barrier_state.confidence == 1.0
        assert barrier_state.position == []
    
    def test_detect_barrier_state_low_confidence_train(self):
        """Test barrier state detection with low confidence train."""
        # Create low confidence train detection
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.5,  # Below threshold of 0.7
            bbox=[100.0, 100.0, 50.0, 20.0],
            center_point=[125.0, 110.0]
        )
        
        detections = [train_detection]
        barrier_state = self.engine._detect_barrier_state(detections)
        
        assert barrier_state is not None
        assert barrier_state.is_down is False  # Should be false due to low confidence
    
    def test_check_track_zone_violations_barrier_up(self):
        """Test no violations when barrier is up."""
        # Set barrier state to up
        self.engine.current_barrier_state = BarrierState(
            is_down=False,
            confidence=1.0,
            position=[],
            detection_time=datetime.now()
        )
        
        # Create track in danger zone
        track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[100.0, 100.0],  # Inside test danger zone
            trajectory=[[100.0, 100.0]],
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            confidence=0.8
        )
        
        alerts = self.engine._check_track_zone_violations([track])
        assert len(alerts) == 0  # No alerts when barrier is up
    
    def test_check_track_zone_violations_barrier_down_violation(self):
        """Test violation detection when barrier is down and object in zone."""
        # Set barrier state to down
        self.engine.current_barrier_state = BarrierState(
            is_down=True,
            confidence=0.9,
            position=[200.0, 200.0],
            detection_time=datetime.now()
        )
        
        # Create track in danger zone
        track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[100.0, 100.0],  # Inside test danger zone (50-150, 50-150)
            trajectory=[[90.0, 90.0], [100.0, 100.0]],
            first_seen=datetime.now() - timedelta(seconds=5),
            last_seen=datetime.now(),
            confidence=0.8
        )
        
        alerts = self.engine._check_track_zone_violations([track])
        
        assert len(alerts) == 1
        alert = alerts[0]
        assert alert.violation_type == ViolationType.BARRIER_VIOLATION
        assert alert.severity == AlertSeverity.CRITICAL
        assert alert.track_id == "track_001"
        assert alert.object_class == "person"
        assert alert.position == [100.0, 100.0]
        assert "person (track track_001)" in alert.description
        assert "test_danger_zone" in alert.description
    
    def test_check_track_zone_violations_outside_zone(self):
        """Test no violations when object is outside safety zones."""
        # Set barrier state to down
        self.engine.current_barrier_state = BarrierState(
            is_down=True,
            confidence=0.9,
            position=[200.0, 200.0],
            detection_time=datetime.now()
        )
        
        # Create track outside danger zone
        track = Track(
            track_id="track_001",
            object_id="car_001",
            class_name="car",
            class_id=2,
            current_position=[300.0, 300.0],  # Outside test danger zone
            trajectory=[[300.0, 300.0]],
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            confidence=0.7
        )
        
        alerts = self.engine._check_track_zone_violations([track])
        assert len(alerts) == 0
    
    def test_alert_cooldown(self):
        """Test alert cooldown prevents duplicate alerts."""
        # Set barrier state to down
        self.engine.current_barrier_state = BarrierState(
            is_down=True,
            confidence=0.9,
            position=[200.0, 200.0],
            detection_time=datetime.now()
        )
        
        # Create track in danger zone
        track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[100.0, 100.0],
            trajectory=[[100.0, 100.0]],
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            confidence=0.8
        )
        
        # First call should generate alert
        alerts1 = self.engine._check_track_zone_violations([track])
        assert len(alerts1) == 1
        
        # Immediate second call should not generate alert (cooldown)
        alerts2 = self.engine._check_track_zone_violations([track])
        assert len(alerts2) == 0
    
    def test_process_frame_complete_workflow(self):
        """Test complete frame processing workflow."""
        # Create train detection (barrier down)
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.9,
            bbox=[200.0, 200.0, 50.0, 20.0],
            center_point=[225.0, 210.0]
        )
        
        # Create track in danger zone
        track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[100.0, 100.0],
            trajectory=[[100.0, 100.0]],
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            confidence=0.8
        )
        
        # Process frame
        alerts = self.engine.process_frame([train_detection], [track])
        
        # Verify barrier state was updated
        assert self.engine.current_barrier_state is not None
        assert self.engine.current_barrier_state.is_down is True
        
        # Verify alert was generated
        assert len(alerts) == 1
        assert len(self.engine.active_alerts) == 1
        assert len(self.engine.alert_history) == 1
    
    def test_get_active_alerts(self):
        """Test getting active alerts."""
        # Initially no active alerts
        alerts = self.engine.get_active_alerts()
        assert len(alerts) == 0
        
        # Process frame to generate alert
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.9,
            bbox=[200.0, 200.0, 50.0, 20.0],
            center_point=[225.0, 210.0]
        )
        
        track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[100.0, 100.0],
            trajectory=[[100.0, 100.0]],
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            confidence=0.8
        )
        
        self.engine.process_frame([train_detection], [track])
        
        # Check active alerts
        alerts = self.engine.get_active_alerts()
        assert len(alerts) == 1
    
    def test_dismiss_alert(self):
        """Test dismissing an alert."""
        # Generate an alert first
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.9,
            bbox=[200.0, 200.0, 50.0, 20.0],
            center_point=[225.0, 210.0]
        )
        
        track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[100.0, 100.0],
            trajectory=[[100.0, 100.0]],
            first_seen=datetime.now(),
            last_seen=datetime.now(),
            confidence=0.8
        )
        
        alerts = self.engine.process_frame([train_detection], [track])
        alert_id = alerts[0].alert_id
        
        # Dismiss the alert
        result = self.engine.dismiss_alert(alert_id)
        assert result is True
        assert len(self.engine.active_alerts) == 0
        
        # Try to dismiss non-existent alert
        result = self.engine.dismiss_alert("non_existent")
        assert result is False
    
    def test_get_barrier_state(self):
        """Test getting current barrier state."""
        # Initially no barrier state
        state = self.engine.get_barrier_state()
        assert state is None
        
        # Process frame to update barrier state
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.9,
            bbox=[200.0, 200.0, 50.0, 20.0],
            center_point=[225.0, 210.0]
        )
        
        self.engine.process_frame([train_detection], [])
        
        state = self.engine.get_barrier_state()
        assert state is not None
        assert state.is_down is True
    
    def test_get_stats(self):
        """Test getting engine statistics."""
        stats = self.engine.get_stats()
        
        assert "active_alerts" in stats
        assert "total_alerts_generated" in stats
        assert "safety_zones_configured" in stats
        assert "barrier_state" in stats
        assert "alert_cooldown_seconds" in stats
        
        assert stats["active_alerts"] == 0
        assert stats["total_alerts_generated"] == 0
        assert stats["safety_zones_configured"] == 1
        assert stats["alert_cooldown_seconds"] == 1.0
    
    def test_alert_history_limit(self):
        """Test alert history size management."""
        # Set a small engine for testing
        engine = SafetyRulesEngine(alert_cooldown_seconds=0.001)
        
        test_zone = SafetyZone(
            name="test_zone",
            x1=0.0,
            y1=0.0,
            x2=100.0,
            y2=100.0,
            violation_type=ViolationType.BARRIER_VIOLATION,
            severity=AlertSeverity.CRITICAL
        )
        engine.add_safety_zone(test_zone)
        
        # Generate many alerts (more than 1000)
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.9,
            bbox=[200.0, 200.0, 50.0, 20.0],
            center_point=[225.0, 210.0]
        )
        
        for i in range(1200):
            track = Track(
                track_id=f"track_{i:04d}",
                object_id=f"person_{i:04d}",
                class_name="person",
                class_id=0,
                current_position=[50.0, 50.0],
                trajectory=[[50.0, 50.0]],
                first_seen=datetime.now(),
                last_seen=datetime.now(),
                confidence=0.8
            )
            
            engine.process_frame([train_detection], [track])
        
        # History should be limited to 1000
        assert len(engine.alert_history) == 1000


class TestDefaultSafetyZones:
    """Test default safety zone creation."""
    
    def test_create_default_safety_zones(self):
        """Test creating default safety zones."""
        zones = create_default_safety_zones()
        
        assert len(zones) == 2
        
        # Check danger zone
        danger_zone = next(z for z in zones if z.name == "track_danger_zone")
        assert danger_zone.violation_type == ViolationType.BARRIER_VIOLATION
        assert danger_zone.severity == AlertSeverity.CRITICAL
        
        # Check approach zone
        approach_zone = next(z for z in zones if z.name == "approach_zone")
        assert approach_zone.violation_type == ViolationType.TRACK_INTRUSION
        assert approach_zone.severity == AlertSeverity.HIGH


# Integration test
class TestSafetyRulesIntegration:
    """Integration tests for safety rules engine."""
    
    def test_full_violation_scenario(self):
        """Test complete violation detection scenario."""
        engine = SafetyRulesEngine(alert_cooldown_seconds=0.1)
        
        # Add default safety zones
        for zone in create_default_safety_zones():
            engine.add_safety_zone(zone)
        
        # Create train detection (barrier down)
        train_detection = DetectionResult(
            class_id=1,
            class_name="train",
            confidence=0.95,
            bbox=[300.0, 250.0, 100.0, 30.0],
            center_point=[350.0, 265.0]
        )
        
        # Create person track in danger zone only 
        person_track = Track(
            track_id="track_001",
            object_id="person_001",
            class_name="person",
            class_id=0,
            current_position=[300.0, 250.0],  # In danger zone only (200-400, 200-300)
            trajectory=[[290.0, 245.0], [300.0, 250.0]],
            first_seen=datetime.now() - timedelta(seconds=2),
            last_seen=datetime.now(),
            confidence=0.85
        )
        
        # Create car track in approach zone only (not in danger zone)
        car_track = Track(
            track_id="track_002",
            object_id="car_001",
            class_name="car", 
            class_id=2,
            current_position=[180.0, 180.0],  # In approach zone only (150-450, 150-350) but not danger zone
            trajectory=[[170.0, 170.0], [180.0, 180.0]],
            first_seen=datetime.now() - timedelta(seconds=1),
            last_seen=datetime.now(),
            confidence=0.9
        )
        
        # Process frame
        alerts = engine.process_frame(
            [train_detection], 
            [person_track, car_track]
        )
        
        # Should generate 3 alerts:
        # - person in danger zone (critical)
        # - person in approach zone (high) 
        # - car in approach zone (high)
        assert len(alerts) == 3
        
        # Check person violations
        person_alerts = [a for a in alerts if a.track_id == "track_001"]
        assert len(person_alerts) == 2
        
        # Critical alert for person in danger zone
        critical_alert = next(a for a in person_alerts if a.severity == AlertSeverity.CRITICAL)
        assert critical_alert.violation_type == ViolationType.BARRIER_VIOLATION
        
        # High alert for person in approach zone  
        high_alert = next(a for a in person_alerts if a.severity == AlertSeverity.HIGH)
        assert high_alert.violation_type == ViolationType.TRACK_INTRUSION
        
        # Check car violation (high)
        car_alerts = [a for a in alerts if a.track_id == "track_002"]
        assert len(car_alerts) == 1
        car_alert = car_alerts[0]
        assert car_alert.severity == AlertSeverity.HIGH
        assert car_alert.violation_type == ViolationType.TRACK_INTRUSION
        
        # Verify barrier state
        assert engine.current_barrier_state.is_down is True
        assert engine.current_barrier_state.confidence == 0.95
        
        # Verify stats
        stats = engine.get_stats()
        assert stats["active_alerts"] == 3
        assert stats["total_alerts_generated"] == 3
        assert stats["barrier_state"]["is_down"] is True