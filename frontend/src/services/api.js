/**
 * API service for backend communication
 * Handles HTTP requests to the railway surveillance backend
 */

const API_BASE_URL = process.env.REACT_APP_API_URL || '';

/**
 * Makes a GET request to the specified endpoint
 *
 * @param {string} endpoint - API endpoint path
 * @returns {Promise<Object>} Response data
 */
export const apiGet = async (endpoint) => {
  try {
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      method: 'GET',
      headers: {
        'Content-Type': 'application/json',
      },
    });

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('API GET error:', error);
    throw error;
  }
};

/**
 * Makes a POST request to the specified endpoint
 *
 * @param {string} endpoint - API endpoint path
 * @param {Object} data - Request body data
 * @returns {Promise<Object>} Response data
 */
export const apiPost = async (endpoint, data = {}) => {
  try {
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(data),
    });

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error('API POST error:', error);
    throw error;
  }
};

/**
 * Health check endpoint
 *
 * @returns {Promise<Object>} Health status
 */
export const healthCheck = () => apiGet('/api/health');
