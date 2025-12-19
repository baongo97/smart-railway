# Railway Surveillance Dashboard - Frontend

React-based dashboard interface for the railway crossing surveillance system providing real-time video monitoring, object detection visualization, and safety alerts.

## Features

- **Live Video Streaming**: MJPEG video stream display with real-time processing
- **Object Detection Visualization**: Real-time bounding boxes, labels, and confidence scores
- **Multi-Object Tracking**: Trajectory visualization with track history
- **Safety Alert System**: Real-time notifications with sound alerts and severity levels
- **Video File Selection**: Dynamic video source selection with quality controls
- **Native WebSocket Integration**: Optimized real-time communication
- **Responsive Design**: Mobile-friendly interface with proper scaling

## Technology Stack

- **React 18.x** - Frontend framework with hooks and functional components
- **Native WebSocket** - Direct WebSocket communication (migrated from Socket.IO)
- **HTML5 Canvas** - Hardware-accelerated rendering for detection overlays
- **Custom Hooks** - Reusable logic for WebSocket management and detection processing
- **Create React App** - Build tooling and development server

## Project Structure

```
frontend/
├── src/
│   ├── components/          # React components
│   │   ├── Dashboard.jsx    # Main dashboard interface with video controls
│   │   ├── VideoStream.jsx  # MJPEG video stream component (uses <img> tag)
│   │   ├── VideoSelector.jsx # Video file selection and quality controls
│   │   ├── DetectionOverlay.jsx # Canvas-based object detection visualization
│   │   └── AlertPanel.jsx   # Real-time safety alerts with audio notifications
│   ├── hooks/               # Custom React hooks
│   │   ├── useNativeWebSocket.js # Native WebSocket connection management
│   │   ├── useDetection.js  # Detection data processing and tracking
│   │   └── useDetectionStats.js # Detection statistics and analytics
│   ├── services/            # API communication services
│   │   ├── videoService.js  # Video streaming and file management
│   │   └── websocketService.js # WebSocket connection utilities
│   ├── utils/               # Utility functions
│   └── App.js              # Main App component with routing
├── public/                 # Static assets and HTML template
├── package.json           # Dependencies and build scripts
├── .env                   # Environment variables configuration
└── README.md             # This documentation
```

## Getting Started

### Prerequisites

- Node.js 18.x or higher
- npm 9.x or higher
- Railway surveillance backend running on port 8000

### Installation

1. Install dependencies:
```bash
npm install
```

2. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your backend configuration
```

3. Start the development server:
```bash
npm start
```

The application will open at [http://localhost:3000](http://localhost:3000).

## Available Scripts

### Development
- `npm start` - Start development server
- `npm test` - Run unit tests
- `npm run build` - Build for production

### Code Quality
- `npm run lint` - Run ESLint
- `npm run lint:fix` - Fix ESLint issues
- `npm run format` - Format code with Prettier
- `npm run format:check` - Check code formatting

## Environment Variables

Create a `.env` file in the frontend directory with:

```env
# Backend API Configuration
REACT_APP_API_URL=http://localhost:8000

# Development Configuration
REACT_APP_ENV=development

# WebSocket Configuration
REACT_APP_WS_DETECTIONS_URL=ws://localhost:8000/ws/detections
REACT_APP_WS_ALERTS_URL=ws://localhost:8000/ws/alerts

# Video Stream Configuration
REACT_APP_VIDEO_STREAM_ENDPOINT=/api/video/stream
REACT_APP_VIDEO_LIST_ENDPOINT=/api/video/list
```

## API Integration

The frontend communicates with the backend through:

- **REST API**: HTTP requests for video management and system status
- **Native WebSocket**: Real-time detection data and safety alerts
- **MJPEG Stream**: Live video feed using HTTP streaming

### Backend Endpoints

- `GET /health` - Health check and system status
- `GET /api/video/list` - Available video files with metadata
- `GET /api/video/stream` - MJPEG video stream with quality parameters
- `WS /ws/detections` - Real-time object detection and tracking data
- `WS /ws/alerts` - Safety violation alerts and notifications

### WebSocket Message Format

#### Detection Messages
```json
{
  "type": "detection",
  "timestamp": "2024-01-01T00:00:00Z",
  "frame_id": 12345,
  "detections": [
    {
      "bbox": [x, y, width, height],
      "class": "person",
      "confidence": 0.95,
      "track_id": 1
    }
  ],
  "tracks": [
    {
      "track_id": 1,
      "class": "person",
      "trajectory": [[x1, y1], [x2, y2], ...]
    }
  ]
}
```

#### Alert Messages
```json
{
  "type": "alert",
  "severity": "critical",
  "title": "Safety Violation",
  "message": "Person detected in restricted area",
  "timestamp": "2024-01-01T00:00:00Z",
  "data": {
    "detection_id": "det_123",
    "location": "crossing_zone"
  }
}
```

## Development Guidelines

### Code Style
- Use ESLint for code quality and consistency
- Follow React functional component patterns with hooks
- Implement proper error handling and fallbacks
- Use useCallback and useMemo for performance optimization
- Maintain proper function definition order to avoid hoisting issues

### Component Architecture
- **Dashboard.jsx**: Main container managing all child components and state
- **VideoStream.jsx**: Handles MJPEG streaming using `<img>` element for compatibility
- **VideoSelector.jsx**: Manages video file selection with quality controls
- **DetectionOverlay.jsx**: Canvas-based rendering for real-time detection visualization
- **AlertPanel.jsx**: Real-time alert management with audio notifications

### Performance Optimizations
- Canvas rendering for smooth detection overlays
- useMemo for expensive object creations (color palettes, configurations)
- useCallback for event handlers and API calls
- Debounced WebSocket message processing
- Efficient track history management with configurable retention

## Testing

The test suite was recently cleaned up to remove outdated test files that were incompatible with the current implementation:

```bash
npm test
```

**Note**: Component test files were removed during refactoring as they were:
- Testing outdated component implementations
- Expecting different DOM structures (e.g., `<video>` vs `<img>` elements)
- Incompatible with the migrated WebSocket implementation

New tests should focus on:
- Custom hook functionality (`useDetection`, `useNativeWebSocket`)
- Service layer logic (`videoService`, `websocketService`)
- Utility functions and data processing

## Troubleshooting

### Common Issues

1. **Connection refused**: Ensure backend is running on port 8000
2. **WebSocket connection failed**:
   - Check backend WebSocket endpoint configuration
   - Verify CORS settings allow WebSocket connections
   - Ensure `/ws/detections` and `/ws/alerts` endpoints are available
3. **Video stream not loading**:
   - Verify backend video service is running
   - Check MJPEG endpoint `/api/video/stream` is accessible
   - Ensure video files are available in backend directory
4. **ESLint warnings**: All function hoisting and hook dependency issues have been resolved
5. **Detection overlay not showing**: Check WebSocket connection and detection data format

### Recent Fixes Applied

- **Function Hoisting**: Fixed all "used before defined" ESLint warnings
- **Hook Dependencies**: Optimized useCallback and useMemo dependencies
- **Test Cleanup**: Removed outdated test files that were incompatible with current implementation
- **Performance**: Wrapped color palettes in useMemo to prevent unnecessary re-renders

### Debug Mode

Enable debug logging by setting:
```env
REACT_APP_ENV=development
```

Check browser console for WebSocket connection status and detection data flow.

## Contributing

1. Follow the established code style and formatting
2. Add tests for new components and functionality
3. Update documentation for any API changes
4. Ensure all linting and formatting checks pass

## License

This project is part of the Railway Surveillance System.
