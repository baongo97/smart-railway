import { useState, useEffect, useRef, useCallback } from 'react';

/**
 * Custom hook for native WebSocket connection management
 * Compatible with FastAPI WebSocket endpoints
 *
 * @param {string} url - WebSocket server URL
 * @param {Object} options - Connection options
 * @returns {Object} WebSocket connection state and utilities
 */
export const useNativeWebSocket = (url, options = {}) => {
  const [isConnected, setIsConnected] = useState(false);
  const [connectionError, setConnectionError] = useState(null);
  const [lastMessage, setLastMessage] = useState(null);
  const wsRef = useRef(null);
  const reconnectTimeoutRef = useRef(null);
  const reconnectAttemptsRef = useRef(0);

  const {
    autoConnect = true,
    reconnectInterval = 3000,
    maxReconnectAttempts = 5,
    onConnect,
    onDisconnect,
    onError,
    onMessage,
  } = options;

  /**
   * Connect to WebSocket server
   */
  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      return;
    }

    try {
      // Close existing connection if any
      if (wsRef.current) {
        wsRef.current.close();
      }

      wsRef.current = new WebSocket(url);

      wsRef.current.onopen = () => {
        setIsConnected(true);
        setConnectionError(null);
        reconnectAttemptsRef.current = 0;
        onConnect?.();
        console.log('WebSocket connected to:', url);
      };

      wsRef.current.onclose = (event) => {
        setIsConnected(false);
        onDisconnect?.(event);
        console.log('WebSocket disconnected:', event.code, event.reason);

        // Attempt reconnection if auto-connect is enabled
        if (autoConnect && reconnectAttemptsRef.current < maxReconnectAttempts) {
          reconnectAttemptsRef.current += 1;
          reconnectTimeoutRef.current = setTimeout(() => {
            connect();
          }, reconnectInterval);
        }
      };

      wsRef.current.onerror = (error) => {
        setConnectionError('WebSocket connection failed');
        setIsConnected(false);
        onError?.(error);
        console.error('WebSocket error:', error);
      };

      wsRef.current.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          setLastMessage(data);
          onMessage?.(data);
        } catch (error) {
          console.error('Failed to parse WebSocket message:', error);
          setLastMessage({ raw: event.data });
          onMessage?.({ raw: event.data });
        }
      };
    } catch (error) {
      setConnectionError(error.message);
      onError?.(error);
      console.error('Failed to create WebSocket connection:', error);
    }
  }, [url, autoConnect, reconnectInterval, maxReconnectAttempts, onConnect, onDisconnect, onError, onMessage]);

  /**
   * Disconnect from WebSocket server
   */
  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setIsConnected(false);
    reconnectAttemptsRef.current = 0;
  }, []);

  /**
   * Send message to WebSocket server
   *
   * @param {any} data - Message data (will be JSON stringified)
   */
  const sendMessage = useCallback((data) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      try {
        const message = typeof data === 'string' ? data : JSON.stringify(data);
        wsRef.current.send(message);
        return true;
      } catch (error) {
        console.error('Failed to send WebSocket message:', error);
        return false;
      }
    }
    console.warn('WebSocket is not connected');
    return false;
  }, []);

  /**
   * Send ping message to keep connection alive
   */
  const sendPing = useCallback(() => {
    return sendMessage('ping');
  }, [sendMessage]);

  // Auto-connect on mount
  useEffect(() => {
    if (autoConnect) {
      connect();
    }

    return () => {
      disconnect();
    };
  }, [autoConnect, connect, disconnect]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
      }
    };
  }, []);

  return {
    isConnected,
    connectionError,
    lastMessage,
    connect,
    disconnect,
    sendMessage,
    sendPing,
    readyState: wsRef.current?.readyState || WebSocket.CLOSED,
  };
};

/**
 * Hook for alerts WebSocket connection using native WebSocket
 *
 * @returns {Object} Alerts WebSocket connection state and utilities
 */
export const useAlertsWebSocket = () => {
  const wsUrl = process.env.REACT_APP_WS_URL || 'ws://localhost:8000';
  const alertsEndpoint = process.env.REACT_APP_ALERTS_WS_ENDPOINT || '/ws/alerts';

  return useNativeWebSocket(`${wsUrl}${alertsEndpoint}`, {
    autoConnect: true,
    reconnectInterval: 3000,
    maxReconnectAttempts: 10,
  });
};

/**
 * Hook for detections WebSocket connection using native WebSocket
 * Note: This endpoint may not exist in the backend yet
 *
 * @returns {Object} Detections WebSocket connection state and utilities
 */
export const useDetectionsWebSocket = () => {
  const wsUrl = process.env.REACT_APP_WS_URL || 'ws://localhost:8000';
  const detectionsEndpoint = process.env.REACT_APP_DETECTION_WS_ENDPOINT || '/ws/detections';

  return useNativeWebSocket(`${wsUrl}${detectionsEndpoint}`, {
    autoConnect: true,
    reconnectInterval: 3000,
    maxReconnectAttempts: 10,
  });
};

export default useNativeWebSocket;