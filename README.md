# Railway Surveillance System

AI-powered railway crossing surveillance system using YOLOv8 for real-time object detection and safety monitoring with in-memory processing.

## 🏗️ Project Structure

```
railway-surveillance/
├── backend/                    # FastAPI backend service
│   ├── main.py                # Application entry point
│   ├── api/                   # REST API endpoints
│   │   ├── routes.py         # Detection & video processing endpoints
│   │   └── websocket.py      # WebSocket alert broadcasting
│   ├── config/                # Settings and configuration
│   │   └── settings.py       # Pydantic settings (database-free)
│   ├── detection/             # YOLO detection module
│   │   └── yolo_detector.py  # YOLOv8 detector implementation (fine-tuning support)
│   ├── services/              # Business logic services
│   │   ├── video_processor.py # Multi-threaded video processing
│   │   ├── tracking.py       # In-memory object tracking
│   │   ├── safety_rules.py   # Railway safety violation detection
│   │   └── alert_integration.py # Alert processing integration
│   ├── dataset_processor/     # Dataset conversion tools
│   │   ├── __init__.py       # Module exports
│   │   └── rcvd_converter.py # Railway dataset to YOLO format converter
│   ├── datasets/              # Training datasets
│   │   ├── rcvd/             # Railway Crossing Video Dataset (YOLO format)
│   │   │   ├── dataset.yaml  # Dataset configuration
│   │   │   ├── images/       # Images (train/val/test splits)
│   │   │   └── labels/       # YOLO format annotations
│   │   └── rcvd_sample/      # Sample dataset structure
│   ├── simulator/             # Dataset simulation tools
│   │   ├── __init__.py       # Module exports
│   │   ├── simulate_railway_data.py # Railway scenario simulation
│   │   ├── monitor_simulation.py # Simulation monitoring
│   │   └── config/
│   │       └── simulation.json # Simulation configuration
│   ├── tests/                 # Unit tests (166 tests)
│   │   ├── test_detection.py # YOLO detector tests
│   │   ├── test_video_processor.py # Video processing tests
│   │   ├── test_tracking.py  # Object tracking tests
│   │   ├── test_safety_rules.py # Safety rules engine tests
│   │   ├── test_websocket.py # WebSocket functionality tests
│   │   ├── test_alert_integration.py # Alert integration tests
│   │   ├── test_simulate_railway_data.py # Simulation tests
│   │   ├── test_monitor_simulation.py # Monitoring tests
│   │   └── test_fine_tuning.py # Fine-tuning component tests
│   ├── benchmark_evaluation.py # Performance evaluation script
│   ├── benchmark_results/     # Evaluation reports and metrics
│   ├── fine_tune_model.py     # YOLOv8 fine-tuning script
│   ├── test_fine_tuning.py    # Fine-tuning validation script
│   ├── requirements.txt       # Python dependencies (no database)
│   ├── yolov8n.pt            # Base YOLO model weights
│   ├── yolov8_railway.pt     # Fine-tuned railway model (generated after training)
│   └── venv/                  # Virtual environment
├── frontend/                  # React frontend (Phase 4)
│   ├── src/                   # React source code
│   │   ├── components/       # React components
│   │   ├── hooks/           # Custom React hooks
│   │   └── services/        # API service layer
│   ├── build/               # Production build
│   └── package.json         # Node.js dependencies
├── docs/                      # Documentation
│   ├── tracking_doc.md       # Object tracking documentation
│   ├── video_processor_doc.md # Video processing documentation
│   └── yolo_detector_doc.md  # YOLO detectosr documentation
├── docker-compose.yml         # Docker services configuration
├── .env                       # Environment variables
├── .env.example              # Environment template
└── README.md                 # This file
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Git

### Setup & Installation

1. **Clone and navigate:**
```bash
git clone <repository-url>
cd railway-surveillance/backend
```

2. **Setup virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. **Configure environment (optional):**
```bash
# Create .env file for custom settings
echo "YOLO_MODEL_PATH=yolov8n.pt" > .env
echo "DETECTION_CONFIDENCE=0.5" >> .env
echo "VIDEO_SOURCE=0" >> .env
```

4. **Run the API server:**
```bash
python main.py
# Or: uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

5. **Test the setup:**
```bash
curl http://localhost:8000/api/health
```

Expected response:
```json
{
  "status": "healthy", 
  "message": "Railway Surveillance API is running"
}
```

6. **Run tests (optional):**
```bash
python -m pytest tests/ -v
```

Expected: 166 tests pass with complete system coverage.

## 🔧 Configuration

All configuration is managed through environment variables in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `0.0.0.0` | API server host |
| `API_PORT` | `8000` | API server port |
| `YOLO_MODEL_PATH` | `yolov8n.pt` | YOLO model weights |
| `VIDEO_SOURCE` | `0` | Video input source (camera index or file path) |
| `DETECTION_CONFIDENCE` | `0.5` | Detection threshold (0.0-1.0) |

## 🎯 Real-time Architecture

- **In-Memory Processing**: No database dependency for maximum speed
- **Multi-threaded Pipeline**: Separate threads for video capture and detection
- **Low Latency**: <50ms processing time for real-time safety applications

## 📚 API Documentation

Once the server is running, you can access:
- **Interactive API Docs**: http://localhost:8000/docs
- **ReDoc Documentation**: http://localhost:8000/redoc

### Current Endpoints
- `GET /api/health` - Health check endpoint
- `GET /api/` - Root endpoint with API information
- `POST /api/detect` - Upload image for object detection
- `POST /api/process-video` - Process video file or stream for detection
- `WS /ws/alerts` - Real-time WebSocket alert broadcasting

## 🧪 Development & Testing

### Running Tests
```bash
cd backend
source venv/bin/activate
python -m pytest tests/ -v
```

### Test Coverage
- **Detection Module**: YOLODetector functionality and error handling
- **Video Processing**: Multi-threaded frame capture and processing pipeline
- **Object Tracking**: In-memory centroid tracking across frames
- **Safety Rules**: Railway violation detection and alert generation
- **WebSocket Alerts**: Real-time alert broadcasting and connection management
- **Alert Integration**: Seamless processing between components
- **Simulation Tools**: Railway crossing scenario generation and testing
- **Fine-Tuning**: Dataset conversion, model training, and integration
- **Performance Monitoring**: System evaluation and benchmarking
- **Configuration**: Settings validation and environment variable loading
- **Integration**: End-to-end system with safety monitoring
- **API Endpoints**: Complete REST and WebSocket functionality

### Code Quality
- **Type Hints**: Full type annotation coverage
- **Docstrings**: Google-style documentation for all functions
- **PEP8 Compliance**: Consistent code formatting
- **Modular Design**: Files kept under 500 lines for maintainability

## 🎯 Performance Metrics

Current system capabilities:
- **Detection Speed**: 15-30 FPS real-time processing
- **API Response**: <100ms for image detection, <50ms for health endpoints
- **Memory Usage**: <4GB total footprint (includes YOLO model)
- **Threading**: Separate capture and processing threads for optimal performance
- **Processing Latency**: <50ms per frame for real-time safety applications

## 🤖 Model Fine-Tuning

### Railway-Specific Model Training
The system supports fine-tuning YOLOv8 models on railway-specific datasets for improved accuracy.

#### Dataset Preparation
```bash
# Convert railway crossing dataset to YOLO format
python dataset_processor/rcvd_converter.py <source_dataset> datasets/rcvd

# Supported annotation formats: XML (Pascal VOC), JSON (COCO), TXT
```

#### Model Training
```bash
# Fine-tune YOLOv8 on railway data
python fine_tune_model.py --dataset datasets/rcvd --epochs 50

# Custom configuration
python fine_tune_model.py --dataset datasets/rcvd \
  --epochs 100 --batch 32 --imgsz 640 --lr0 0.001
```

#### Railway-Specific Classes
| Class ID | Name | Description |
|----------|------|-------------|
| 0 | person | Pedestrians and people in crossing area |
| 1 | car | Vehicles (cars, trucks, buses, motorcycles) |
| 2 | train | Trains, locomotives, and rail vehicles |
| 3 | barrier | Railway crossing barriers and gates |
| 4 | signal | Traffic signals and railway signals |
| 5 | crossing | Railway crossing areas and infrastructure |

#### Automatic Model Detection
The YOLODetector automatically prioritizes fine-tuned models:
1. `yolov8_railway.pt` (production fine-tuned model)
2. `yolov8n.pt` (fallback base model)

```bash
# Check which model is being used
python -c "
from detection.yolo_detector import YOLODetector
detector = YOLODetector()
info = detector.get_model_info()
print(f'Model: {info[\"model_type\"]}')
print(f'Fine-tuned: {info[\"is_fine_tuned\"]}')
"
```

#### Testing Fine-Tuning Components
```bash
# Validate fine-tuning infrastructure
python test_fine_tuning.py

# Run fine-tuning unit tests
python -m pytest tests/test_fine_tuning.py -v
```

## 🔄 Development Roadmap

See [TASKS.md](TASKS.md) for detailed implementation tracking and [PLANNING.md](PLANNING.md) for complete architecture documentation.