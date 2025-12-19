import { useState, useRef, useCallback } from 'react';
import VideoStream from './VideoStream';
import AlertPanel from './AlertPanel';
import VideoSelector from './VideoSelector';
// Removed useDetection hook - not needed since alerts system is working

/**
 * Dashboard component - Main interface for railway surveillance system
 * Combines video stream, detection overlays, and alert panel
 *
 * @returns {JSX.Element} Dashboard component
 */
const Dashboard = () => {
  const [videoDimensions, setVideoDimensions] = useState({ width: 0, height: 0 });
  const [selectedAlert, setSelectedAlert] = useState(null);
  const [selectedVideo, setSelectedVideo] = useState(null);
  const videoContainerRef = useRef(null);


  // Detection data and WebSocket connection

  /**
   * Handle video load event
   */
  const handleVideoLoad = useCallback((videoInfo) => {
    setVideoDimensions({
      width: videoInfo.width,
      height: videoInfo.height,
    });
  }, []);

  /**
   * Handle video resize event
   */
  const handleVideoResize = useCallback((width, height) => {
    setVideoDimensions({ width, height });
  }, []);

  /**
   * Handle video error
   */
  const handleVideoError = useCallback((error) => {
    console.error('Video stream error:', error);
  }, []);

  /**
   * Handle alert click
   */
  const handleAlertClick = useCallback((alert) => {
    setSelectedAlert(alert);
    // Could implement alert-specific actions here
    console.log('Alert clicked:', alert);
  }, []);

  /**
   * Handle alert dismiss
   */
  const handleAlertDismiss = useCallback((alertId) => {
    if (selectedAlert?.id === alertId) {
      setSelectedAlert(null);
    }
  }, [selectedAlert]);

  /**
   * Handle video selection
   */
  const handleVideoSelect = useCallback((videoInfo) => {
    setSelectedVideo(videoInfo);
    console.log('Video selected:', videoInfo);
  }, []);

  return (
    <div className="dashboard" style={{
      minHeight: '100vh',
      height: 'auto',
      overflow: 'auto',
      display: 'flex',
      flexDirection: 'column'
    }}>
      {/* Dashboard Header */}
      <header className="dashboard-header">
        <h1>Railway Crossing Surveillance</h1>

      </header>

      {/* Main Dashboard Content */}
      <div className="dashboard-content" style={{
        flex: '1',
        padding: '20px',
        overflow: 'visible'
      }}>

        {/* Video Section */}
        <div className="video-section" style={{ marginBottom: '20px' }}>
          <div className="video-status" style={{ marginBottom: '10px' }}>
            <span className="detection-status">🎯 Detection Active</span>
          </div>

          <div
            ref={videoContainerRef}
            className="video-container"
            style={{
              width: '100%',
              height: '50vh',
              maxHeight: '600px',
              minHeight: '300px',
              border: '1px solid #ddd',
              borderRadius: '8px',
              overflow: 'hidden',
              position: 'relative',
              backgroundColor: '#000'
            }}
          >
            <VideoStream
              streamUrl={selectedVideo?.streamUrl}
              onVideoLoad={handleVideoLoad}
              onVideoError={handleVideoError}
              onVideoResize={handleVideoResize}
              className="main-video"
            />

          </div>

        {/* Video Selection */}
        <div className="video-selection-section">
          <VideoSelector
            onVideoSelect={handleVideoSelect}
            selectedVideo={selectedVideo?.filename}
            className="video-selector"
          />
        </div>
        </div>

        {/* Alert Section */}
        <div className="alert-section" style={{ marginBottom: '20px' }}>
          <AlertPanel
            onAlertClick={handleAlertClick}
            onAlertDismiss={handleAlertDismiss}
            maxAlerts={100}
            showTimestamps={true}
            enableSound={true}
            className="main-alerts"
          />
        </div>
      </div>

      {/* Selected Alert Detail */}
      {selectedAlert && (
        <div className="alert-detail-modal">
          <div className="modal-content">
            <h3>Alert Details</h3>
            <div className="alert-info">
              <p><strong>Type:</strong> {selectedAlert.title}</p>
              <p><strong>Severity:</strong> {selectedAlert.severity}</p>
              <p><strong>Time:</strong> {selectedAlert.timestamp.toLocaleString()}</p>
              <p><strong>Message:</strong> {selectedAlert.message}</p>

              {selectedAlert.data && Object.keys(selectedAlert.data).length > 0 && (
                <div className="alert-data">
                  <strong>Additional Data:</strong>
                  <pre>{JSON.stringify(selectedAlert.data, null, 2)}</pre>
                </div>
              )}
            </div>

            <button
              onClick={() => setSelectedAlert(null)}
              className="close-button"
            >
              Close
            </button>
          </div>
        </div>
      )}

      {/* Footer */}
      <footer className="dashboard-footer">
        <div className="system-info">
          <span>Railway Surveillance System v1.0</span>
          <span>•</span>
          <span>Real-time AI Detection</span>
          {selectedVideo && (
            <>
              <span>•</span>
              <span>Video: {selectedVideo.filename}</span>
              <span>•</span>
              <span>Quality: {selectedVideo.quality}</span>
            </>
          )}
          {videoDimensions.width > 0 && (
            <>
              <span>•</span>
              <span>Stream: {videoDimensions.width}×{videoDimensions.height}</span>
            </>
          )}
        </div>
      </footer>
    </div>
  );
};

export default Dashboard;