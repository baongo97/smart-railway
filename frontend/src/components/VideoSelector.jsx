import React, { useState, useEffect, useCallback } from 'react';
import VideoService from '../services/videoService';

/**
 * Video selector component for choosing video files to stream
 * @param {Object} props - Component properties
 * @param {Function} props.onVideoSelect - Callback when video is selected
 * @param {string} props.selectedVideo - Currently selected video filename
 * @param {string} props.className - CSS class name
 */
const VideoSelector = ({
  onVideoSelect,
  selectedVideo,
  className = '',
}) => {
  const [videos, setVideos] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [quality, setQuality] = useState('medium');

  /**
   * Handle video selection
   */
  const handleVideoSelect = useCallback((filename) => {
    // Always request detection from backend, frontend controls display
    const streamUrl = VideoService.getStreamUrl(filename, quality, true);
    onVideoSelect?.({
      filename,
      streamUrl,
      quality,
    });
  }, [quality, onVideoSelect]);

  /**
   * Load videos from backend
   */
  const loadVideos = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);

      const response = await VideoService.getVideoList();
      setVideos(response.videos || []);

      // Auto-select first compatible video if none selected
      if (!selectedVideo && response.videos && response.videos.length > 0) {
        const compatibleVideo = response.videos.find(v => v.metadata?.compatible === true);
        const firstVideo = compatibleVideo || response.videos[0];
        handleVideoSelect(firstVideo.filename);
      }
    } catch (err) {
      setError(`Failed to load videos: ${err.message}`);
      console.error('Error loading videos:', err);
    } finally {
      setLoading(false);
    }
  }, [selectedVideo, handleVideoSelect]);

  /**
   * Load available videos on component mount
   */
  useEffect(() => {
    loadVideos();
  }, [loadVideos]);

  /**
   * Handle quality change
   */
  const handleQualityChange = (newQuality) => {
    setQuality(newQuality);
    if (selectedVideo) {
      // Always request detection from backend, frontend controls display
      const streamUrl = VideoService.getStreamUrl(selectedVideo, newQuality, true);
      onVideoSelect?.({
        filename: selectedVideo,
        streamUrl,
        quality: newQuality,
      });
    }
  };

  /**
   * Format file size for display
   */
  const formatFileSize = (bytes) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  /**
   * Format duration for display
   */
  const formatDuration = (seconds) => {
    if (!seconds || seconds === 0) return 'Unknown';
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = Math.floor(seconds % 60);
    return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`;
  };

  if (loading) {
    return (
      <div className={`video-selector loading ${className}`}>
        <div className="loading-spinner"></div>
        <p>Loading videos...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className={`video-selector error ${className}`}>
        <div className="error-message">
          <h4>Video Loading Error</h4>
          <p>{error}</p>
          <button onClick={loadVideos} className="retry-button">
            Retry
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className={`video-selector ${className}`}>
      <div className="selector-header">
        <h3>Video Source</h3>
        <button onClick={loadVideos} className="refresh-button" title="Refresh video list">
          🔄
        </button>
      </div>

      {videos.length === 0 ? (
        <div className="no-videos">
          <p>No video files found</p>
          <p className="hint">Add MP4 files to the backend/videos/ directory</p>
        </div>
      ) : (
        <div className="video-dropdown-container">
          <select
            className="video-dropdown"
            value={selectedVideo || ''}
            onChange={(e) => handleVideoSelect(e.target.value)}
          >
            <option value="" disabled>
              Select a video file...
            </option>
            {videos.map((video) => (
              <option
                key={video.filename}
                value={video.filename}
                disabled={video.metadata?.compatible === false}
              >
                {video.filename}
                {video.metadata?.compatible === false ? ' (Incompatible)' : ''}
                {video.metadata?.width && video.metadata?.height ?
                  ` - ${video.metadata.width}×${video.metadata.height}` : ''
                }
                {video.metadata?.duration ?
                  ` - ${formatDuration(video.metadata.duration)}` : ''
                }
              </option>
            ))}
          </select>

          {/* Video Details Panel */}
          {selectedVideo && (
            <div className="selected-video-details">
              {(() => {
                const video = videos.find(v => v.filename === selectedVideo);
                if (!video) return null;

                return (
                  <div className="video-details-panel">
                    <h4>{video.filename}</h4>

                    <div className="video-metadata">
                      {video.metadata?.compatible === false ? (
                        <span className="compatibility-warning">⚠️ Incompatible codec (AV1 not supported)</span>
                      ) : video.metadata && Object.keys(video.metadata).length > 0 ? (
                        <div className="metadata-grid">
                          <span className="compatibility-ok">✓ Compatible</span>
                          <span className="resolution">
                            Resolution: {video.metadata.width}×{video.metadata.height}
                          </span>
                          <span className="duration">
                            Duration: {formatDuration(video.metadata.duration)}
                          </span>
                          <span className="fps">
                            FPS: {Math.round(video.metadata.fps)}
                          </span>
                        </div>
                      ) : (
                        <span className="no-metadata">No metadata available</span>
                      )}
                    </div>

                    <div className="file-metadata">
                      <span className="file-size">Size: {formatFileSize(video.size)}</span>
                      <span className="modified">
                        Modified: {new Date(video.modified).toLocaleDateString()}
                      </span>
                    </div>

                    {video.error && (
                      <div className="video-error">
                        ⚠️ {video.error}
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>
          )}
        </div>
      )}

      <div className="quality-selector">
        <label htmlFor="quality-select">Stream Quality:</label>
        <select
          id="quality-select"
          value={quality}
          onChange={(e) => handleQualityChange(e.target.value)}
          className="quality-select"
        >
          <option value="low">Low (640×480, 15fps)</option>
          <option value="medium">Medium (1280×720, 30fps)</option>
          <option value="high">High (1920×1080, 30fps)</option>
        </select>
      </div>

      <div className="video-count">
        {videos.length} video{videos.length !== 1 ? 's' : ''} available
      </div>
    </div>
  );
};

export default VideoSelector;