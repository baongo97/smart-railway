import React, { useState, useEffect, useCallback } from 'react';
import { useAlertsWebSocket } from '../hooks/useNativeWebSocket';

/**
 * AlertPanel component for displaying safety violation alerts
 * Shows real-time alerts, alert history, and alert management controls
 *
 * @param {Object} props - Component properties
 * @param {Function} props.onAlertClick - Callback when alert is clicked
 * @param {Function} props.onAlertDismiss - Callback when alert is dismissed
 * @param {number} props.maxAlerts - Maximum number of alerts to display
 * @param {boolean} props.showTimestamps - Whether to show alert timestamps
 * @param {boolean} props.enableSound - Whether to play sound notifications
 * @returns {JSX.Element} AlertPanel component
 */
const AlertPanel = ({
  onAlertClick,
  onAlertDismiss,
  maxAlerts = 50,
  showTimestamps = true,
  enableSound = true,
  className = '',
  style = {},
}) => {
  const [alerts, setAlerts] = useState([]);
  const [unreadCount, setUnreadCount] = useState(0);
  const [filter, setFilter] = useState('all'); // 'all', 'critical', 'warning', 'info'
  const [isExpanded, setIsExpanded] = useState(true);

  // WebSocket connection for real-time alerts
  const {
    isConnected,
    lastMessage,
    connectionError,
  } = useAlertsWebSocket();

  // Alert severity levels
  const severityLevels = {
    critical: { color: '#FF4444', icon: '🚨', priority: 3 },
    warning: { color: '#FF8800', icon: '⚠️', priority: 2 },
    info: { color: '#4444FF', icon: 'ℹ️', priority: 1 },
  };

  /**
   * Play alert sound
   */
  const playAlertSound = useCallback(() => {
    // Create audio context for alert sound
    try {
      const audioContext = new (window.AudioContext || window.webkitAudioContext)();
      const oscillator = audioContext.createOscillator();
      const gainNode = audioContext.createGain();

      oscillator.connect(gainNode);
      gainNode.connect(audioContext.destination);

      oscillator.frequency.value = 800;
      oscillator.type = 'sine';
      gainNode.gain.value = 0.3;

      oscillator.start();
      oscillator.stop(audioContext.currentTime + 0.2);
    } catch (error) {
      console.warn('Could not play alert sound:', error);
    }
  }, []);

  /**
   * Dismiss alert by ID
   *
   * @param {string} alertId - Alert ID to dismiss
   */
  const dismissAlert = useCallback((alertId) => {
    setAlerts(prevAlerts => {
      const alertToRemove = prevAlerts.find(alert => alert.id === alertId);
      if (alertToRemove && !alertToRemove.isRead) {
        setUnreadCount(prev => Math.max(0, prev - 1));
      }
      return prevAlerts.filter(alert => alert.id !== alertId);
    });

    onAlertDismiss?.(alertId);
  }, [onAlertDismiss]);

  /**
   * Add new alert to the list
   *
   * @param {Object} alertData - Alert data from backend
   */
  const addAlert = useCallback((alertData) => {
    const newAlert = {
      id: alertData.id || Date.now(),
      type: alertData.type || 'safety_violation',
      severity: alertData.severity || 'warning',
      title: alertData.title || 'Safety Alert',
      message: alertData.message || 'A safety violation has been detected',
      timestamp: new Date(alertData.timestamp || Date.now()),
      isRead: false,
      data: alertData.data || {},
    };

    setAlerts(prevAlerts => {
      const updatedAlerts = [newAlert, ...prevAlerts].slice(0, maxAlerts);
      return updatedAlerts;
    });

    setUnreadCount(prev => prev + 1);

    // Play sound notification
    if (enableSound && newAlert.severity === 'critical') {
      playAlertSound();
    }

    // Auto-dismiss info alerts after 10 seconds
    if (newAlert.severity === 'info') {
      setTimeout(() => {
        dismissAlert(newAlert.id);
      }, 10000);
    }
  }, [maxAlerts, enableSound, playAlertSound, dismissAlert]);

  /**
   * Mark alert as read
   *
   * @param {string} alertId - Alert ID to mark as read
   */
  const markAsRead = useCallback((alertId) => {
    setAlerts(prevAlerts => {
      return prevAlerts.map(alert => {
        if (alert.id === alertId && !alert.isRead) {
          setUnreadCount(prev => Math.max(0, prev - 1));
          return { ...alert, isRead: true };
        }
        return alert;
      });
    });
  }, []);

  /**
   * Clear all alerts
   */
  const clearAllAlerts = useCallback(() => {
    setAlerts([]);
    setUnreadCount(0);
  }, []);

  /**
   * Get filtered alerts based on current filter
   */
  const filteredAlerts = alerts.filter(alert => {
    if (filter === 'all') return true;
    return alert.severity === filter;
  });

  /**
   * Format timestamp for display
   *
   * @param {Date} timestamp - Alert timestamp
   * @returns {string} Formatted time string
   */
  const formatTimestamp = useCallback((timestamp) => {
    const now = new Date();
    const diff = now - timestamp;

    if (diff < 60000) { // Less than 1 minute
      return 'Just now';
    } else if (diff < 3600000) { // Less than 1 hour
      return `${Math.floor(diff / 60000)}m ago`;
    } else if (diff < 86400000) { // Less than 24 hours
      return `${Math.floor(diff / 3600000)}h ago`;
    } else {
      return timestamp.toLocaleDateString();
    }
  }, []);

  // Process incoming WebSocket messages
  useEffect(() => {
    if (lastMessage && lastMessage.type === 'alert' && lastMessage.data) {
      // Map backend Alert format to frontend format
      const backendAlert = lastMessage.data;
      const frontendAlert = {
        id: backendAlert.alert_id,
        type: backendAlert.violation_type,
        severity: backendAlert.severity === 'critical' ? 'critical' :
                 backendAlert.severity === 'high' ? 'warning' :
                 backendAlert.severity === 'medium' ? 'warning' : 'info',
        title: `${backendAlert.violation_type.replace('_', ' ')} Alert`,
        message: backendAlert.description,
        timestamp: backendAlert.timestamp,
        data: {
          track_id: backendAlert.track_id,
          object_class: backendAlert.object_class,
          position: backendAlert.position,
          is_active: backendAlert.is_active
        }
      };

      addAlert(frontendAlert);
    }
  }, [lastMessage, addAlert]);

  return (
    <div className={`alert-panel ${className}`} style={style}>
      {/* Alert Panel Header */}
      <div className="alert-header">
        <div className="alert-title">
          <h3>Safety Alerts</h3>
          {unreadCount > 0 && (
            <span className="unread-count">{unreadCount}</span>
          )}
        </div>

        <div className="alert-controls">
          <button
            className="toggle-button"
            onClick={() => setIsExpanded(!isExpanded)}
          >
            {isExpanded ? '▼' : '▶'}
          </button>
        </div>
      </div>

      {/* Connection Status */}
      {!isConnected && (
        <div className="connection-status error">
          <span>⚠️ Disconnected from alert system</span>
          {connectionError && <small>{connectionError}</small>}
        </div>
      )}

      {isExpanded && (
        <>
          {/* Alert Filters */}
          <div className="alert-filters">
            <select
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              className="filter-select"
            >
              <option value="all">All Alerts ({alerts.length})</option>
              <option value="critical">Critical</option>
              <option value="warning">Warning</option>
              <option value="info">Info</option>
            </select>

            {alerts.length > 0 && (
              <button
                onClick={clearAllAlerts}
                className="clear-button"
              >
                Clear All
              </button>
            )}
          </div>

          {/* Alert List */}
          <div className="alert-list">
            {filteredAlerts.length === 0 ? (
              <div className="no-alerts">
                <p>No alerts to display</p>
              </div>
            ) : (
              filteredAlerts.map(alert => (
                <div
                  key={alert.id}
                  className={`alert-item ${alert.severity} ${alert.isRead ? 'read' : 'unread'}`}
                  onClick={() => {
                    markAsRead(alert.id);
                    onAlertClick?.(alert);
                  }}
                >
                  <div className="alert-icon">
                    {severityLevels[alert.severity]?.icon || 'ℹ️'}
                  </div>

                  <div className="alert-content">
                    <div className="alert-title-row">
                      <span className="alert-type">{alert.title}</span>
                      {showTimestamps && (
                        <span className="alert-timestamp">
                          {formatTimestamp(alert.timestamp)}
                        </span>
                      )}
                    </div>

                    <div className="alert-message">
                      {alert.message}
                    </div>

                    {alert.data && Object.keys(alert.data).length > 0 && (
                      <div className="alert-details">
                        {Object.entries(alert.data).map(([key, value]) => (
                          <span key={key} className="detail-item">
                            {key}: {String(value)}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <button
                    className="dismiss-button"
                    onClick={(e) => {
                      e.stopPropagation();
                      dismissAlert(alert.id);
                    }}
                  >
                    ✕
                  </button>
                </div>
              ))
            )}
          </div>
        </>
      )}
    </div>
  );
};

export default AlertPanel;