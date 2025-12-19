import React, { useRef, useEffect, useState, useCallback } from 'react';

/**
 * VideoStream component for displaying live video feed from the backend
 * Handles video streaming, error states, and provides video metadata
 *
 * @param {Object} props - Component properties
 * @param {string} props.streamUrl - Video stream URL
 * @param {Function} props.onVideoLoad - Callback when video loads
 * @param {Function} props.onVideoError - Callback when video error occurs
 * @param {Function} props.onVideoResize - Callback when video dimensions change
 * @param {Object} props.style - Additional CSS styles
 * @param {string} props.className - CSS class name
 * @returns {JSX.Element} VideoStream component
 */
const VideoStream = ({
  streamUrl,
  onVideoLoad,
  onVideoError,
  onVideoResize,
  style = {},
  className = '',
  autoPlay = true,
  controls = false,
  muted = true,
}) => {
  const videoRef = useRef(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  const [videoInfo, setVideoInfo] = useState({
    width: 0,
    height: 0,
    duration: 0,
  });

  const defaultStreamUrl = streamUrl ||
    `${process.env.REACT_APP_API_URL || 'http://localhost:8000'}/api/video/stream?filename=test1_converted.mp4&quality=medium`;

  /**
   * Handle video load event
   */
  const handleVideoLoad = useCallback(() => {
    if (videoRef.current) {
      const { naturalWidth, naturalHeight } = videoRef.current;
      const info = {
        width: naturalWidth || 0,
        height: naturalHeight || 0,
        duration: 0, // MJPEG stream doesn't have duration
      };

      setVideoInfo(info);
      setIsLoading(false);
      setError(null);

      onVideoLoad?.(info);
      onVideoResize?.(naturalWidth, naturalHeight);
    }
  }, [onVideoLoad, onVideoResize]);

  /**
   * Handle video error event
   */
  const handleVideoError = useCallback((event) => {
    const errorMessage = event.target.error
      ? `Video error: ${event.target.error.message || 'Unknown error'}`
      : 'Failed to load video stream';

    setError(errorMessage);
    setIsLoading(false);
    onVideoError?.(errorMessage);
  }, [onVideoError]);

  /**
   * Handle video resize event
   */
  const handleVideoResize = useCallback(() => {
    if (videoRef.current) {
      const { videoWidth, videoHeight } = videoRef.current;
      setVideoInfo(prev => ({
        ...prev,
        width: videoWidth,
        height: videoHeight,
      }));
      onVideoResize?.(videoWidth, videoHeight);
    }
  }, [onVideoResize]);

  /**
   * Retry video loading
   */
  const retryLoad = useCallback(() => {
    if (videoRef.current) {
      setError(null);
      setIsLoading(true);
      videoRef.current.load();
    }
  }, []);


  // Set up video event listeners
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    video.addEventListener('loadedmetadata', handleVideoLoad);
    video.addEventListener('error', handleVideoError);
    video.addEventListener('resize', handleVideoResize);

    return () => {
      video.removeEventListener('loadedmetadata', handleVideoLoad);
      video.removeEventListener('error', handleVideoError);
      video.removeEventListener('resize', handleVideoResize);
    };
  }, [handleVideoLoad, handleVideoError, handleVideoResize]);

  return (
    <div className={`video-stream-container ${className}`} style={{
      display: 'flex',
      justifyContent: 'center',
      alignItems: 'center',
      width: '100%',
      height: '100%',
      position: 'relative',
      ...style
    }}>
      {isLoading && (
        <div className="video-loading">
          <div className="loading-spinner"></div>
          <p>Loading video stream...</p>
        </div>
      )}

      {error && (
        <div className="video-error">
          <div className="error-message">
            <h3>Video Stream Error</h3>
            <p>{error}</p>
            <button
              onClick={retryLoad}
              className="retry-button"
            >
              Retry
            </button>
          </div>
        </div>
      )}

      <img
        ref={videoRef}
        src={defaultStreamUrl}
        alt="Video stream"
        style={{
          maxWidth: '100%',
          maxHeight: '100%',
          width: 'auto',
          height: 'auto',
          objectFit: 'contain',
          display: error ? 'none' : 'block',
        }}
        onLoad={handleVideoLoad}
        onError={handleVideoError}
      />

      {videoInfo.width > 0 && (
        <div className="video-info">
          <span>
            {videoInfo.width} × {videoInfo.height}
            {videoInfo.duration > 0 && ` • ${Math.round(videoInfo.duration)}s`}
          </span>
        </div>
      )}
    </div>
  );
};

// Export utilities for parent components
VideoStream.getVideoElement = (ref) => ref?.current?.querySelector('video');
VideoStream.getVideoDimensions = (ref) => {
  const video = VideoStream.getVideoElement(ref);
  return video ? {
    width: video.videoWidth,
    height: video.videoHeight,
  } : { width: 0, height: 0 };
};

export default VideoStream;