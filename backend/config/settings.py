from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """
    Application settings configuration.
    
    Attributes:
        yolo_model_path: Path to YOLO model weights
        video_source: Video input source (webcam index or file path)  
        detection_confidence: Minimum confidence threshold for detections
        api_host: API server host address
        api_port: API server port number
    """
    yolo_model_path: str = "yolov8n.pt"
    video_source: str = "0"
    detection_confidence: float = 0.5
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    database_url: str

    class Config:
        env_file = ".env"
        env_file_encoding = 'utf-8'