# Documentation of video_processor.py
The video_processor.py is a sophisticated multi-threaded video processing service designed for real-time railway surveillance. Here's how it works:

🏗️ Architecture Overview

The video processor uses a producer-consumer pattern with two separate threads:
- Capture Thread: Continuously reads frames from video source
- Processing Thread: Processes frames through YOLO detection

📋 Core Components

1. VideoStreamConfig (video_processor.py:23-51)

Configuration class that defines processing parameters:
VideoStreamConfig(
    source="video.mp4",           # Video file, camera (0), or URL
    fps_target=15.0,              # Target processing speed
    frame_buffer_size=10,         # Queue size for frame buffering
    detection_confidence=0.5,     # YOLO confidence threshold
    resize_width=640,             # Frame resize for efficiency
    resize_height=480
)

2. FrameData (video_processor.py:54-69)

Container that holds frame information:
FrameData(
    frame=numpy_array,            # OpenCV image data
    timestamp=1693123456.789,     # When frame was captured
    frame_id=42,                  # Sequential ID
    detections=[]                 # YOLO results (added during processing)
)

3. VideoProcessor (video_processor.py:72-432)

The main processing engine with multi-threaded architecture.

🔄 Processing Pipeline

Step 1: Initialization (video_processor.py:87-123)

processor = VideoProcessor(config, yolo_detector)
- Creates frame queue with configurable buffer size
- Initializes YOLO detector or uses provided one
- Sets up threading components and statistics tracking

Step 2: Video Source Validation (video_processor.py:125-164)

processor.validate_video_source()
- File Sources: Checks file existence and supported formats (mp4, avi, mov, mkv, webm, flv)
- Camera Sources: Tests camera availability (source="0" for webcam)
- URL Sources: Validates network stream accessibility
- Performs test frame read to ensure source is functional

Step 3: Multi-threaded Processing (video_processor.py:319-372)

When processor.start() is called:

🎥 Capture Thread (video_processor.py:200-264)

Runs _capture_frames() method:
while self.is_running:
    ret, frame = video_capture.read()     # Read frame from source
    frame = cv2.resize(frame, (640, 480)) # Resize for efficiency
    frame_data = FrameData(frame, timestamp, frame_id)
    self.frame_queue.put(frame_data)      # Add to processing queue
    time.sleep(1.0 / fps_target)          # Frame rate control

Key Features:
- Frame Rate Control: Sleeps between captures to maintain target FPS
- Frame Resizing: Standardizes frame size for consistent processing
- Queue Management: Non-blocking queue insertion (skips frames if queue full)
- FPS Calculation: Tracks actual capture rate vs target
- Error Handling: Gracefully handles video end-of-file or camera disconnection

🔍 Processing Thread (video_processor.py:266-317)

Runs _process_frames() method:
while self.is_running:
    frame_data = self.frame_queue.get(timeout=1.0)  # Get frame from queue
    detections = detector.detect(frame_data.frame)   # Run YOLO detection
    frame_data.detections = detections               # Store results
    detection_callback(frame_data)                   # Notify callback

Key Features:
- YOLO Integration: Runs object detection on each frame
- Performance Tracking: Measures processing time per frame
- Callback System: Notifies external systems of detection results
- Statistics: Tracks processed frames, detection counts, average processing time

📊 Queue-Based Buffering

The system uses a bounded queue (video_processor.py:105) for frame buffering:

[Capture Thread] → [Frame Queue] → [Processing Thread]
    📹              🗂️ (10 frames)      🤖 YOLO

Benefits:
- Decoupling: Capture and processing can run at different speeds
- Frame Dropping: If processing is slow, older frames are dropped
- Memory Control: Fixed buffer size prevents memory overflow
- Real-time Focus: Prioritizes recent frames over old ones

📈 Performance Monitoring

The processor tracks comprehensive statistics (video_processor.py:412-419):
stats = {
    "frames_captured": 1250,        # Total frames read from source
    "frames_processed": 1240,       # Total frames through YOLO
    "detections_count": 45,         # Total objects detected
    "fps_actual": 14.8,             # Actual capture rate
    "processing_time_avg": 0.067    # Average YOLO processing time (67ms)
}

🛠️ Usage Example

# Create configuration
config = VideoStreamConfig(
    source="railway_cam.mp4",
    fps_target=20.0,
    detection_confidence=0.7
)

# Initialize processor
processor = VideoProcessor(config)

# Define callback for detection results
def handle_detections(frame_data):
    print(f"Frame {frame_data.frame_id}: Found {len(frame_data.detections)} objects")
    for detection in frame_data.detections:
        print(f"  - {detection.class_name}: {detection.confidence:.2f}")

# Start processing
processor.start(handle_detections)

# Monitor performance
stats = processor.get_stats()
print(f"Processing at {stats['fps_actual']:.1f} FPS")

# Stop when done
processor.stop()

🎯 Railway Surveillance Context

For railway crossing monitoring, this processor:
- Detects Objects: Cars, trains, pedestrians, barriers
- Real-time Analysis: Processes 15-30 FPS for immediate response
- Safety Monitoring: Identifies potential safety violations
- Data Collection: Stores detection results for analysis
- Alert Generation: Triggers callbacks for dangerous situations

The multi-threaded design ensures the system can handle real-time video streams while maintaining consistent YOLO detection performance for railway safety applications.