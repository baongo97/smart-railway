"""
Unit tests for object tracking functionality.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from datetime import datetime
from unittest.mock import Mock

from services.tracking import ObjectTracker, Track, TrackZone
from detection.yolo_detector import DetectionResult


class TestTrackZone:
    """Test TrackZone functionality."""
    
    def test_contains_point_inside(self):
        """Test point inside zone."""
        zone = TrackZone("test_zone", 0, 0, 100, 100)
        assert zone.contains_point(50, 50) is True
    
    def test_contains_point_outside(self):
        """Test point outside zone."""
        zone = TrackZone("test_zone", 0, 0, 100, 100)
        assert zone.contains_point(150, 150) is False
    
    def test_contains_point_on_boundary(self):
        """Test point on zone boundary."""
        zone = TrackZone("test_zone", 0, 0, 100, 100)
        assert zone.contains_point(0, 0) is True
        assert zone.contains_point(100, 100) is True


class TestObjectTracker:
    """Test ObjectTracker functionality."""
    
    @pytest.fixture
    def tracker(self):
        """Create ObjectTracker instance for testing."""
        return ObjectTracker(
            max_distance=50.0,
            max_consecutive_misses=3,
            max_trajectory_length=10
        )
    
    @pytest.fixture
    def sample_detection(self):
        """Create sample DetectionResult for testing."""
        return DetectionResult(
            class_id=0,
            class_name="person",
            confidence=0.8,
            bbox=[10.0, 10.0, 50.0, 50.0],
            center_point=[30.0, 30.0]
        )
    
    def test_tracker_initialization(self, tracker):
        """Test tracker initialization."""
        assert len(tracker.active_tracks) == 0
        assert tracker.next_track_id == 1
        assert tracker.max_distance == 50.0
        assert tracker.max_consecutive_misses == 3
        assert tracker.max_trajectory_length == 10
    
    def test_add_track_zone(self, tracker):
        """Test adding track zone."""
        zone = TrackZone("danger_zone", 0, 0, 100, 100)
        tracker.add_track_zone(zone)
        
        assert len(tracker.track_zones) == 1
        assert tracker.track_zones[0].name == "danger_zone"
    
    def test_calculate_distance(self, tracker):
        """Test distance calculation."""
        pos1 = [0.0, 0.0]
        pos2 = [3.0, 4.0]
        distance = tracker._calculate_distance(pos1, pos2)
        assert distance == 5.0  # 3-4-5 triangle
    
    def test_calculate_distance_invalid_positions(self, tracker):
        """Test distance calculation with invalid positions."""
        pos1 = [0.0]  # Invalid: only 1 coordinate
        pos2 = [3.0, 4.0]
        distance = tracker._calculate_distance(pos1, pos2)
        assert distance == float('inf')
    
    def test_generate_track_id(self, tracker):
        """Test track ID generation."""
        track_id1 = tracker._generate_track_id()
        track_id2 = tracker._generate_track_id()
        
        assert track_id1 == "track_0001"
        assert track_id2 == "track_0002"
        assert track_id1 != track_id2
    
    def test_create_new_track(self, tracker, sample_detection):
        """Test creating new track from detection."""
        track = tracker._create_new_track(sample_detection)
        
        assert track.track_id == "track_0001"
        assert track.object_id == "person_track_0001"
        assert track.class_name == "person"
        assert track.class_id == 0
        assert track.current_position == [30.0, 30.0]
        assert len(track.trajectory) == 1
        assert track.trajectory[0] == [30.0, 30.0]
        assert track.confidence == 0.8
        assert track.consecutive_misses == 0
    
    def test_update_with_single_detection(self, tracker, sample_detection):
        """Test tracker update with single detection."""
        tracks = tracker.update([sample_detection])
        
        assert len(tracks) == 1
        assert len(tracker.active_tracks) == 1
        
        track = tracks[0]
        assert track.class_name == "person"
        assert track.current_position == [30.0, 30.0]
    
    def test_update_with_multiple_detections(self, tracker):
        """Test tracker update with multiple detections."""
        detection1 = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[10.0, 10.0, 50.0, 50.0], center_point=[30.0, 30.0]
        )
        detection2 = DetectionResult(
            class_id=1, class_name="car", confidence=0.9, 
            bbox=[100.0, 100.0, 200.0, 200.0], center_point=[150.0, 150.0]
        )
        
        tracks = tracker.update([detection1, detection2])
        
        assert len(tracks) == 2
        assert len(tracker.active_tracks) == 2
        
        # Check that different classes created separate tracks
        track_classes = [track.class_name for track in tracks]
        assert "person" in track_classes
        assert "car" in track_classes
    
    def test_update_track_movement(self, tracker, sample_detection):
        """Test tracking object movement across frames."""
        # Initial detection
        tracks = tracker.update([sample_detection])
        initial_track = tracks[0]
        initial_track_id = initial_track.track_id
        
        # Move detection slightly
        moved_detection = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[20.0, 20.0, 60.0, 60.0], center_point=[40.0, 40.0]
        )
        
        tracks = tracker.update([moved_detection])
        
        assert len(tracks) == 1
        moved_track = tracks[0]
        
        # Should be same track
        assert moved_track.track_id == initial_track_id
        assert moved_track.current_position == [40.0, 40.0]
        
        # Trajectory should have 2 points
        assert len(moved_track.trajectory) == 2
        assert moved_track.trajectory[0] == [30.0, 30.0]
        assert moved_track.trajectory[1] == [40.0, 40.0]
    
    def test_track_assignment_distance_limit(self, tracker):
        """Test track assignment respects distance limit."""
        # Create initial track
        detection1 = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[10.0, 10.0, 50.0, 50.0], center_point=[30.0, 30.0]
        )
        tracker.update([detection1])
        
        # Create detection far away (beyond max_distance=50)
        far_detection = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[200.0, 200.0, 240.0, 240.0], center_point=[220.0, 220.0]
        )
        tracks = tracker.update([far_detection])
        
        # Should create new track instead of updating existing
        assert len(tracks) == 2
        assert len(tracker.active_tracks) == 2
    
    def test_track_cleanup_after_misses(self, tracker, sample_detection):
        """Test track cleanup after consecutive misses."""
        # Create initial track
        tracker.update([sample_detection])
        assert len(tracker.active_tracks) == 1
        
        # Update without detections (simulating misses)
        for _ in range(tracker.max_consecutive_misses + 1):
            tracker.update([])
        
        # Track should be removed
        assert len(tracker.active_tracks) == 0
    
    def test_trajectory_length_limit(self, tracker, sample_detection):
        """Test trajectory length limit."""
        # Create initial track
        tracker.update([sample_detection])
        
        # Add many detections to exceed trajectory limit
        for i in range(15):  # More than max_trajectory_length=10
            detection = DetectionResult(
                class_id=0, class_name="person", confidence=0.8, 
                bbox=[10.0+i, 10.0+i, 50.0+i, 50.0+i], center_point=[30.0+i, 30.0+i]
            )
            tracks = tracker.update([detection])
        
        track = tracks[0]
        
        # Trajectory should not exceed max length
        assert len(track.trajectory) <= tracker.max_trajectory_length
        assert len(track.trajectory) == 10  # Should be exactly max length
    
    def test_get_tracks_in_zone(self, tracker):
        """Test getting tracks in specific zone."""
        # Add zone
        zone = TrackZone("test_zone", 0, 0, 100, 100)
        tracker.add_track_zone(zone)
        
        # Add track inside zone
        inside_detection = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[10.0, 10.0, 50.0, 50.0], center_point=[50.0, 50.0]
        )
        tracker.update([inside_detection])
        
        # Add track outside zone
        outside_detection = DetectionResult(
            class_id=1, class_name="car", confidence=0.9, 
            bbox=[200.0, 200.0, 240.0, 240.0], center_point=[220.0, 220.0]
        )
        tracker.update([outside_detection])
        
        # Get tracks in zone
        tracks_in_zone = tracker.get_tracks_in_zone("test_zone")
        
        assert len(tracks_in_zone) == 1
        assert tracks_in_zone[0].class_name == "person"
    
    def test_get_tracks_in_nonexistent_zone(self, tracker, sample_detection):
        """Test getting tracks in nonexistent zone."""
        tracker.update([sample_detection])
        tracks_in_zone = tracker.get_tracks_in_zone("nonexistent_zone")
        assert len(tracks_in_zone) == 0
    
    def test_get_stats(self, tracker, sample_detection):
        """Test getting tracker statistics."""
        # Add zone and track
        zone = TrackZone("test_zone", 0, 0, 100, 100)
        tracker.add_track_zone(zone)
        tracker.update([sample_detection])
        
        stats = tracker.get_stats()
        
        assert stats["active_tracks"] == 1
        assert stats["total_zones"] == 1
        assert stats["next_track_id"] == 1
    
    def test_different_class_objects_separate_tracks(self, tracker):
        """Test that different class objects create separate tracks."""
        person_detection = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[10.0, 10.0, 50.0, 50.0], center_point=[30.0, 30.0]
        )
        car_detection = DetectionResult(
            class_id=1, class_name="car", confidence=0.9, 
            bbox=[20.0, 20.0, 60.0, 60.0], center_point=[40.0, 40.0]
        )
        
        tracks = tracker.update([person_detection, car_detection])
        
        assert len(tracks) == 2
        track_classes = {track.class_name for track in tracks}
        assert track_classes == {"person", "car"}
    
    def test_same_class_close_objects_single_track(self, tracker):
        """Test that same class close objects get assigned to single track."""
        detection1 = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[10.0, 10.0, 50.0, 50.0], center_point=[30.0, 30.0]
        )
        tracks1 = tracker.update([detection1])
        
        # Very close detection of same class
        detection2 = DetectionResult(
            class_id=0, class_name="person", confidence=0.8, 
            bbox=[15.0, 15.0, 55.0, 55.0], center_point=[35.0, 35.0]
        )
        tracks2 = tracker.update([detection2])
        
        # Should still have only one track
        assert len(tracks2) == 1
        assert tracks2[0].track_id == tracks1[0].track_id


if __name__ == "__main__":
    pytest.main([__file__])