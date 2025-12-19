# Object Tracking System Documentation

## Overview

The Object Tracking system is a core component of the Railway Surveillance System that provides real-time tracking of objects (pedestrians, vehicles) across video frames. It uses a simple but effective centroid tracking algorithm optimized for railway crossing monitoring scenarios.

## 🏗️ Core Components

### 1. `services/tracking.py` - Main Tracking Module

**Track Model:**
- Stores object ID, position, trajectory history, timestamps, and confidence scores
- Pydantic-based data model for type safety and validation
- Maintains up to configurable number of trajectory points for movement analysis

**TrackZone:**
- Defines rectangular zones for monitoring (e.g., danger zones, crossing areas)
- Simple coordinate-based containment checking
- Named zones for easy reference in safety rules

**ObjectTracker:**
- Core tracking engine using centroid tracking algorithm
- Handles track creation, updating, and cleanup
- Configurable distance thresholds and lifecycle management

### 2. Enhanced `services/video_processor.py`

**Integration Features:**
- Tracker instance integrated into existing video pipeline
- Tracking statistics added to processor stats
- FrameData enhanced to include both detections and tracks
- Seamless integration with YOLO detection results

### 3. Comprehensive Test Suite in `tests/test_tracking.py`

**Test Coverage:**
- 20 unit tests covering all functionality
- Edge cases and error handling scenarios
- Integration tests with detection pipeline
- Performance and accuracy validation

## 🔄 How It Works

### Video Processing Pipeline
```
Video Frame → YOLO Detection → Object Tracking → Safety Rules (Phase 2)
     ↓              ↓                ↓              
video_processor → DetectionResult[] → Track[] → Alert[] (coming next)
```

### Centroid Tracking Algorithm

1. **Detection Input**: For each frame, YOLO detections are passed to tracker
2. **Distance Calculation**: Tracker calculates Euclidean distances between detection centers and existing track positions
3. **Assignment**: Assigns detections to closest tracks (same object class, within distance threshold)
4. **Track Creation**: Creates new tracks for unmatched detections
5. **Track Updates**: Updates track positions, trajectories, and metadata
6. **Cleanup**: Removes stale tracks after consecutive misses threshold

### Key Features

- **Multi-object tracking** across video frames with unique IDs
- **Configurable zones** for safety monitoring and violation detection
- **Track lifecycle management** with automatic creation, update, and cleanup
- **Trajectory history** with configurable limits for movement analysis
- **Statistics and monitoring** integration with video processor
- **Class-specific tracking** (person vs car tracks maintained separately)
- **Real-time performance** optimized for <50ms latency requirements

## 🧪 Testing and Usage

### 1. Run Unit Tests
```bash
cd /home/baongo/Projects/railway-surveillance/backend
source venv/bin/activate
python -m pytest tests/test_tracking.py -v
```

### 2. Test Integration with Video Processor
```bash
python -m pytest tests/test_video_processor.py -v
```

### 3. Manual Testing Example
```python
from services.tracking import ObjectTracker, TrackZone
from detection.yolo_detector import YOLODetector, DetectionResult

# Create tracker with custom settings
tracker = ObjectTracker(
    max_distance=100.0,      # Max pixels to associate detection with track
    max_consecutive_misses=5, # Frames before removing track
    max_trajectory_length=30  # Max trajectory points stored
)

# Add a danger zone
danger_zone = TrackZone("crossing_zone", 100, 100, 500, 400)
tracker.add_track_zone(danger_zone)

# Simulate detections (normally from YOLO)
detection = DetectionResult(
    class_id=0,
    class_name="person", 
    confidence=0.8,
    bbox=[150.0, 150.0, 50.0, 80.0],
    center_point=[175.0, 190.0]
)

# Update tracker
tracks = tracker.update([detection])
print(f"Active tracks: {len(tracks)}")
print(f"Track ID: {tracks[0].track_id}")
print(f"Position: {tracks[0].current_position}")

# Check tracks in danger zone
dangerous_tracks = tracker.get_tracks_in_zone("crossing_zone")
print(f"Tracks in danger zone: {len(dangerous_tracks)}")
```

### 4. Test with Video Processing
```python
from services.video_processor import VideoProcessor, VideoStreamConfig
from services.tracking import ObjectTracker

# Create processor with tracking
config = VideoStreamConfig("test_video.mp4")
tracker = ObjectTracker()
processor = VideoProcessor(config, tracker=tracker)

# Processing automatically includes tracking
def callback(frame_data):
    print(f"Frame {frame_data.frame_id}: {len(frame_data.detections)} detections, {len(frame_data.tracks)} tracks")

processor.start(callback)
```

## 📊 Configuration Options

### ObjectTracker Parameters

- **`max_distance`**: Maximum pixel distance to associate a detection with an existing track (default: 100.0)
- **`max_consecutive_misses`**: Maximum number of frames without detection before removing a track (default: 10)
- **`max_trajectory_length`**: Maximum number of trajectory points to store per track (default: 50)

### TrackZone Definition

- **`name`**: Unique identifier for the zone
- **`x1, y1`**: Top-left corner coordinates
- **`x2, y2`**: Bottom-right corner coordinates

## 🔗 Integration Points

### Input
- **DetectionResult[]** from `yolo_detector.py`
- Video frames from `video_processor.py`

### Output
- **Track[]** objects for safety rules engine
- Tracking statistics for monitoring
- Zone containment information for violation detection

### Storage
- In-memory dictionary storage with automatic cleanup
- Configurable retention policies
- Real-time processing optimized for low latency

## 🚀 Performance Characteristics

- **Latency**: <50ms processing time per frame
- **Memory**: In-memory storage with configurable limits
- **Scalability**: Handles multiple simultaneous tracks efficiently
- **Accuracy**: Centroid tracking suitable for railway monitoring scenarios

## 🔄 Next Phase Integration

The tracking system is now ready for **Phase 2 Task 9: Railway Safety Rules Engine**, which will:
- Use track positions to detect safety violations
- Monitor tracks in danger zones during barrier closures
- Generate real-time alerts based on track behavior
- Integrate with WebSocket system for live notifications

## 📝 Implementation Notes

- Follows project constraints: <500 lines per file, comprehensive testing, Pydantic models
- Integrates seamlessly with existing Phase 1 architecture
- Maintains backward compatibility with current API endpoints
- Ready for Phase 2 safety rules implementation