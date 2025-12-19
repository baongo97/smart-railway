"""
REST API routes for railway surveillance system.
"""
import asyncio
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import cv2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from detection.yolo_detector import YOLODetector
from services.alert_integration import get_alert_integration_service
from services.video_processor import FrameData

router = APIRouter()
logger = logging.getLogger(__name__)

# Global detector instance
_detector: Optional[YOLODetector] = None


def get_detector() -> YOLODetector:
    """
    Get or create YOLO detector instance.
    
    Returns:
        YOLODetector: Initialized YOLO detector.
        
    Raises:
        HTTPException: If detector initialization fails.
    """
    global _detector
    if _detector is None:
        try:
            _detector = YOLODetector()
            logger.info("YOLO detector initialized")
        except Exception as e:
            logger.error(f"Failed to initialize YOLO detector: {e}")
            raise HTTPException(
                status_code=500, 
                detail=f"Detector initialization failed: {str(e)}"
            )
    return _detector


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    message: str

@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint to verify API status.
    
    Returns:
        HealthResponse: Status and message indicating API health.
    """
    return HealthResponse(
        status="healthy", 
        message="Railway Surveillance API is running"
    )

@router.get("/video/list")
async def list_videos() -> Dict[str, Any]:
    """
    List available video files in the videos directory.

    Returns:
        Dict[str, Any]: List of available video files with metadata.
    """
    try:
        videos_dir = Path("videos")
        if not videos_dir.exists():
            return {"videos": [], "message": "Videos directory not found"}

        videos = []
        for video_file in videos_dir.glob("*.mp4"):
            try:
                # Get basic file info
                stat = video_file.stat()

                # Try to get video metadata using OpenCV
                cap = cv2.VideoCapture(str(video_file))
                metadata = {}
                compatible = False

                if cap.isOpened():
                    # Test if we can actually read a frame (compatibility check)
                    ret, frame = cap.read()
                    compatible = ret and frame is not None

                    # Reset to beginning for metadata
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                    if compatible:
                        metadata = {
                            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                            "fps": cap.get(cv2.CAP_PROP_FPS),
                            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                            "duration": cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0,
                            "compatible": True
                        }
                    else:
                        metadata = {"compatible": False, "error": "Codec not supported by OpenCV"}

                cap.release()

                videos.append({
                    "filename": video_file.name,
                    "path": str(video_file),
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "metadata": metadata
                })
            except Exception as e:
                logger.warning(f"Could not get metadata for {video_file}: {e}")
                videos.append({
                    "filename": video_file.name,
                    "path": str(video_file),
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "metadata": {},
                    "error": str(e)
                })

        # Sort videos: compatible ones first, then by filename
        videos.sort(key=lambda v: (not v["metadata"].get("compatible", False), v["filename"]))

        compatible_count = sum(1 for v in videos if v["metadata"].get("compatible", False))

        return {
            "videos": videos,
            "count": len(videos),
            "compatible_count": compatible_count,
            "message": f"Found {len(videos)} video files ({compatible_count} compatible with OpenCV)"
        }

    except Exception as e:
        logger.error(f"Failed to list videos: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list videos: {str(e)}"
        )


@router.get("/video/stream")
async def stream_video(
    filename: str = Query(..., description="Video filename to stream"),
    quality: str = Query("medium", description="Stream quality: low, medium, high"),
    detect_objects: bool = Query(True, description="Enable object detection with bounding boxes"),
    enable_alerts: bool = Query(True, description="Enable safety alert processing and WebSocket broadcasting")
) -> StreamingResponse:
    """
    Stream video file from the videos directory with optional object detection and alerts.

    Args:
        filename: Name of the video file to stream
        quality: Stream quality setting
        detect_objects: Whether to enable object detection with bounding boxes
        enable_alerts: Whether to enable safety alert processing and WebSocket broadcasting

    Returns:
        StreamingResponse: Video stream response with optional detection overlays and alerts

    Raises:
        HTTPException: If video file not found or streaming fails
    """
    try:
        # Validate filename for security
        if ".." in filename or "/" in filename or "\\" in filename:
            raise HTTPException(
                status_code=400,
                detail="Invalid filename"
            )

        video_path = Path("videos") / filename

        if not video_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Video file '{filename}' not found"
            )

        # Determine quality settings
        quality_settings = {
            "low": {"width": 640, "height": 480, "fps": 15},
            "medium": {"width": 1280, "height": 720, "fps": 30},
            "high": {"width": 1920, "height": 1080, "fps": 30}
        }

        settings = quality_settings.get(quality, quality_settings["medium"])

        async def generate_video_stream():
            """Generate video stream frames with optional object detection."""
            cap = cv2.VideoCapture(str(video_path))

            if not cap.isOpened():
                logger.error(f"Could not open video file: {video_path}")
                return

            # Test compatibility by trying to read first frame
            ret, test_frame = cap.read()
            if not ret or test_frame is None:
                logger.error(f"Video file is not compatible with OpenCV: {video_path}")
                cap.release()
                return

            # Initialize detector if detection is enabled
            detector = None
            if detect_objects:
                try:
                    detector = get_detector()
                    logger.info("Object detection enabled for video stream")
                except Exception as e:
                    logger.warning(f"Could not initialize detector: {e}. Streaming without detection.")

            # Initialize alert service if alerts are enabled
            alert_service = None
            if enable_alerts:
                try:
                    alert_service = get_alert_integration_service()
                    logger.info("Alert system enabled for video stream")
                except Exception as e:
                    logger.warning(f"Could not initialize alert service: {e}. Streaming without alerts.")

            # Reset to beginning
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            try:
                # Calculate frame delay based on target FPS
                frame_delay = 1.0 / settings["fps"] if settings["fps"] > 0 else 1.0 / 30

                frame_count = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        # Loop the video
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue

                    # Resize frame if needed
                    if frame.shape[1] != settings["width"] or frame.shape[0] != settings["height"]:
                        frame = cv2.resize(frame, (settings["width"], settings["height"]))

                    # Perform object detection if enabled and detector is available
                    detections = []
                    if detect_objects and detector is not None:
                        try:
                            detections = detector.detect(frame)
                            if detections:
                                frame = detector.draw_detections(frame, detections)
                                # Log every 30 frames to avoid spam
                                if frame_count % 30 == 0:
                                    class_counts = {}
                                    for det in detections:
                                        class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1
                                    logger.info(f"Frame {frame_count}: detected {len(detections)} objects: {dict(class_counts)}")
                            elif frame_count % 60 == 0:  # Log "no detection" less frequently
                                logger.debug(f"Frame {frame_count}: no objects detected")
                        except Exception as e:
                            logger.warning(f"Detection failed for frame {frame_count}: {e}")

                    # Process alerts if enabled and alert service is available
                    if enable_alerts and alert_service is not None and detections:
                        try:
                            # Create frame data for alert processing
                            frame_data = FrameData(
                                frame=frame.copy(),
                                timestamp=time.time(),
                                frame_id=frame_count
                            )
                            frame_data.detections = detections
                            frame_data.tracks = []  # Basic implementation without tracking

                            # Process frame through safety engine (async) - await completion
                            await alert_service.process_frame_async(frame_data)
                        except Exception as e:
                            logger.warning(f"Alert processing failed for frame {frame_count}: {e}")

                    # Encode frame as JPEG
                    ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ret:
                        continue

                    frame_bytes = buffer.tobytes()

                    # Yield frame in multipart format for video streaming
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

                    # Control frame rate (async sleep)
                    await asyncio.sleep(frame_delay)

                    frame_count += 1

            except Exception as e:
                logger.error(f"Error streaming video: {e}")
            finally:
                cap.release()

        # Return streaming response
        return StreamingResponse(
            generate_video_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Video streaming failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Video streaming failed: {str(e)}"
        )

