"""
In-memory object tracking using simple centroid tracking algorithm.
"""
from datetime import datetime
from typing import Dict, List, Any
from dataclasses import dataclass
import math

from pydantic import BaseModel, Field
from detection.yolo_detector import DetectionResult


class Track(BaseModel):
    """
    Represents a tracked object with position history and metadata.
    
    Attributes:
        track_id: Unique identifier for this track
        object_id: Human-readable object identifier
        class_name: Object class from YOLO detection
        class_id: Object class ID from YOLO detection
        current_position: Current center position [x, y]
        trajectory: List of previous positions [[x1,y1], [x2,y2], ...]
        first_seen: Timestamp when track was first created
        last_seen: Timestamp when track was last updated
        confidence: Latest detection confidence score
        consecutive_misses: Number of frames without detection
    """
    track_id: str
    object_id: str
    class_name: str
    class_id: int
    current_position: List[float] = Field(default_factory=list)
    trajectory: List[List[float]] = Field(default_factory=list)
    first_seen: datetime
    last_seen: datetime
    confidence: float
    consecutive_misses: int = 0


@dataclass
class TrackZone:
    """
    Defines a rectangular tracking zone boundary.
    
    Attributes:
        name: Zone identifier
        x1, y1: Top-left corner coordinates
        x2, y2: Bottom-right corner coordinates
    """
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    
    def contains_point(self, x: float, y: float) -> bool:
        """
        Check if point is within this zone.
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            bool: True if point is inside zone
        """
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class ObjectTracker:
    """
    In-memory object tracker using centroid tracking algorithm.
    
    This tracker assigns detections to existing tracks based on minimum
    distance between detection centers and track positions.
    """
    
    def __init__(
        self,
        max_distance: float = 100.0,
        max_consecutive_misses: int = 10,
        max_trajectory_length: int = 50
    ):
        """
        Initialize object tracker.
        
        Args:
            max_distance: Maximum distance to associate detection with track
            max_consecutive_misses: Max frames without detection before removing track
            max_trajectory_length: Maximum trajectory points to store per track
        """
        self.active_tracks: Dict[str, Track] = {}
        self.next_track_id: int = 1
        self.max_distance = max_distance
        self.max_consecutive_misses = max_consecutive_misses
        self.max_trajectory_length = max_trajectory_length
        self.track_zones: List[TrackZone] = []
    
    def add_track_zone(self, zone: TrackZone) -> None:
        """
        Add a tracking zone boundary.
        
        Args:
            zone: TrackZone to add
        """
        self.track_zones.append(zone)
    
    def _calculate_distance(self, pos1: List[float], pos2: List[float]) -> float:
        """
        Calculate Euclidean distance between two positions.
        
        Args:
            pos1: First position [x, y]
            pos2: Second position [x, y]
            
        Returns:
            float: Distance between positions
        """
        if len(pos1) != 2 or len(pos2) != 2:
            return float('inf')
        
        return math.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)
    
    def _generate_track_id(self) -> str:
        """
        Generate unique track identifier.
        
        Returns:
            str: Unique track ID
        """
        track_id = f"track_{self.next_track_id:04d}"
        self.next_track_id += 1
        return track_id
    
    def _create_new_track(self, detection: DetectionResult) -> Track:
        """
        Create new track from detection.
        
        Args:
            detection: DetectionResult to create track from
            
        Returns:
            Track: New track object
        """
        track_id = self._generate_track_id()
        current_time = datetime.now()
        center_point = detection.center_point
        
        return Track(
            track_id=track_id,
            object_id=f"{detection.class_name}_{track_id}",
            class_name=detection.class_name,
            class_id=detection.class_id,
            current_position=center_point,
            trajectory=[center_point],
            first_seen=current_time,
            last_seen=current_time,
            confidence=detection.confidence,
            consecutive_misses=0
        )
    
    def _update_track(self, track: Track, detection: DetectionResult) -> None:
        """
        Update existing track with new detection.
        
        Args:
            track: Track to update
            detection: New detection data
        """
        current_time = datetime.now()
        center_point = detection.center_point
        
        # Update track data
        track.current_position = center_point
        track.last_seen = current_time
        track.confidence = detection.confidence
        track.consecutive_misses = 0
        
        # Add to trajectory, maintaining max length
        track.trajectory.append(center_point)
        if len(track.trajectory) > self.max_trajectory_length:
            track.trajectory.pop(0)
    
    def _cleanup_stale_tracks(self) -> None:
        """Remove tracks that haven't been updated for too long."""
        tracks_to_remove = []
        
        for track_id, track in self.active_tracks.items():
            if track.consecutive_misses > self.max_consecutive_misses:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.active_tracks[track_id]
    
    def update(self, detections: List[DetectionResult]) -> List[Track]:
        """
        Update tracking with new detections.
        
        Args:
            detections: List of current frame detections
            
        Returns:
            List[Track]: Updated list of active tracks
        """
        # Increment miss counter for all tracks
        for track in self.active_tracks.values():
            track.consecutive_misses += 1
        
        # Track assignment using Hungarian algorithm (simplified greedy approach)
        used_detections = set()
        
        # For each detection, find closest track
        for i, detection in enumerate(detections):
            detection_center = detection.center_point
            best_track_id = None
            min_distance = float('inf')
            
            # Find closest existing track
            for track_id, track in self.active_tracks.items():
                if track.class_id != detection.class_id:
                    continue  # Only match same class objects
                
                distance = self._calculate_distance(
                    track.current_position, 
                    detection_center
                )
                
                if distance < min_distance and distance < self.max_distance:
                    min_distance = distance
                    best_track_id = track_id
            
            # Update existing track or create new one
            if best_track_id is not None:
                self._update_track(self.active_tracks[best_track_id], detection)
                used_detections.add(i)
            else:
                # Create new track for unmatched detection
                new_track = self._create_new_track(detection)
                self.active_tracks[new_track.track_id] = new_track
                used_detections.add(i)
        
        # Clean up stale tracks
        self._cleanup_stale_tracks()
        
        return list(self.active_tracks.values())
    
    def get_tracks_in_zone(self, zone_name: str) -> List[Track]:
        """
        Get tracks currently in specified zone.
        
        Args:
            zone_name: Name of zone to check
            
        Returns:
            List[Track]: Tracks currently in zone
        """
        zone = next((z for z in self.track_zones if z.name == zone_name), None)
        if zone is None:
            return []
        
        tracks_in_zone = []
        for track in self.active_tracks.values():
            if len(track.current_position) == 2:
                x, y = track.current_position
                if zone.contains_point(x, y):
                    tracks_in_zone.append(track)
        
        return tracks_in_zone
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get tracker statistics.
        
        Returns:
            Dict: Tracking statistics
        """
        return {
            "active_tracks": len(self.active_tracks),
            "total_zones": len(self.track_zones),
            "next_track_id": self.next_track_id - 1
        }