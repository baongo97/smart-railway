/**
 * Video streaming service for interacting with backend video endpoints
 */

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

/**
 * Video streaming service class
 */
class VideoService {
  /**
   * Get list of available videos from backend
   * @returns {Promise<Object>} Video list response
   */
  static async getVideoList() {
    try {
      const response = await fetch(`${API_BASE_URL}/api/video/list`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Error fetching video list:', error);
      throw error;
    }
  }

  /**
   * Get video stream URL
   * @param {string} filename - Video filename
   * @param {string} quality - Stream quality (low, medium, high)
   * @param {boolean} detectObjects - Enable object detection with bounding boxes
   * @returns {string} Stream URL
   */
  static getStreamUrl(filename, quality = 'medium', detectObjects = true) {
    const params = new URLSearchParams({
      filename,
      quality,
      detect_objects: detectObjects.toString()
    });
    return `${API_BASE_URL}/api/video/stream?${params.toString()}`;
  }

  /**
   * Check if video streaming is available
   * @returns {Promise<boolean>} True if streaming is available
   */
  static async checkStreamingAvailable() {
    try {
      const response = await fetch(`${API_BASE_URL}/api/health`);
      return response.ok;
    } catch (error) {
      console.error('Error checking streaming availability:', error);
      return false;
    }
  }

  /**
   * Get video metadata
   * @param {string} filename - Video filename
   * @returns {Promise<Object|null>} Video metadata or null
   */
  static async getVideoMetadata(filename) {
    try {
      const videoList = await this.getVideoList();
      const video = videoList.videos.find(v => v.filename === filename);
      return video ? video.metadata : null;
    } catch (error) {
      console.error('Error getting video metadata:', error);
      return null;
    }
  }
}

export default VideoService;