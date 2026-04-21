import { useEffect, useRef, useState, useCallback } from 'react';

interface WebSocketMessage {
  type: string;
  [key: string]: any;
}

interface AiMessage {
  content: string;
  timestamp: string;
  isStreaming: boolean;
}

interface SimulationStart {
  simulationId: string;
  connectivity: any;
  config: any;
}

interface SimulationFrame {
  simulationId: string;
  timePoint: number;
  regionActivations: Record<string, number>;
  globalMetrics: {
    meanActivity: number;
    synchrony: number;
    dominantFrequency: number;
    complexity?: number;
  };
  frameNumber: number;
}

interface SimulationProgress {
  simulationId: string;
  progress: number;
  currentTime: number;
  totalTime: number;
}

interface SimulationComplete {
  simulationId: string;
  results: {
    timeSeriesUrl: string;
    totalFrames: number;
    diagnosticInsights: string[];
  };
}

interface WebSocketCallbacks {
  onAiMessage: (msg: AiMessage) => void;
  onSimulationStart: (sim: SimulationStart) => void;
  onSimulationFrame: (frame: SimulationFrame) => void;
  onSimulationProgress: (progress: SimulationProgress) => void;
  onSimulationComplete: (result: SimulationComplete) => void;
}

export function useBrainAssistantWebSocket(callbacks: WebSocketCallbacks) {
  const [isConnected, setIsConnected] = useState(false);
  const [isReconnecting, setIsReconnecting] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | undefined>(undefined);
  const sessionIdRef = useRef<string>(Math.random().toString(36).substring(7));
  const messageBufferRef = useRef<string[]>([]);

  const connect = useCallback(() => {
    // Get authentication token from localStorage or session
    const token = localStorage.getItem('access_token') || sessionStorage.getItem('access_token');

    if (!token) {
      console.error('No authentication token available for WebSocket connection');
      setIsConnected(false);
      return;
    }

    // Determine WebSocket URL based on environment
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = process.env.NEXT_PUBLIC_WS_HOST || window.location.host;
    // Include token as query parameter for WebSocket authentication
    // Note: WebSocket endpoint is under /api/v1 prefix
    const wsUrl = `${protocol}//${host}/api/v1/ws/brain-assistant/${sessionIdRef.current}?token=${encodeURIComponent(token)}`;

    // Don't log the URL as it contains the authentication token (security risk)
    // Only log connection status without sensitive information

    try {
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        // WebSocket connected successfully
        setIsConnected(true);
        setIsReconnecting(false);

        // Send any buffered messages
        while (messageBufferRef.current.length > 0) {
          const message = messageBufferRef.current.shift();
          if (message) {
            ws.send(message);
          }
        }

        // Send initial ping
        ws.send(JSON.stringify({ type: 'ping' }));
      };

      ws.onmessage = (event) => {
        try {
          const message: WebSocketMessage = JSON.parse(event.data);

          switch (message.type) {
            case 'ai_message':
              callbacks.onAiMessage(message as unknown as AiMessage);
              break;

            case 'simulation_start':
              callbacks.onSimulationStart(message as unknown as SimulationStart);
              break;

            case 'simulation_frame':
              callbacks.onSimulationFrame(message as unknown as SimulationFrame);
              break;

            case 'simulation_progress':
              callbacks.onSimulationProgress(message as unknown as SimulationProgress);
              break;

            case 'simulation_complete':
              callbacks.onSimulationComplete(message as unknown as SimulationComplete);
              break;

            case 'pong':
              // Health check response received
              break;

            case 'error':
              // Handle error message from server - could trigger UI notification
              break;

            default:
              // Unhandled message type - ignore in production
          }
        } catch (error) {
          console.error('Error parsing WebSocket message:', error);
        }
      };

      ws.onerror = (_event) => {
        // WebSocket error events don't provide detailed error information for security reasons
        // Only log if we're not connected (to avoid logging transient connection errors)
        if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
          console.warn('WebSocket connection error occurred. Will attempt to reconnect...');
        }
        // The actual error details will be provided in the onclose event
      };

      ws.onclose = (event) => {
        // WebSocket connection closed
        setIsConnected(false);
        wsRef.current = null;

        // Attempt to reconnect after a delay
        if (!event.wasClean) {
          setIsReconnecting(true);
          reconnectTimeoutRef.current = setTimeout(() => {
            // Attempting to reconnect
            connect();
          }, 3000);
        }
      };
    } catch (error) {
      console.error('Failed to create WebSocket connection:', error);
      setIsConnected(false);
      setIsReconnecting(true);

      // Retry connection
      reconnectTimeoutRef.current = setTimeout(() => {
        connect();
      }, 3000);
    }
  }, [callbacks]);

  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
    }

    if (wsRef.current) {
      wsRef.current.close(1000, 'User disconnect');
      wsRef.current = null;
    }

    setIsConnected(false);
    setIsReconnecting(false);
  }, []);

  const sendMessage = useCallback(async (message: string) => {
    const data = JSON.stringify({
      type: 'message',
      message: message,
      timestamp: new Date().toISOString()
    });

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(data);
    } else {
      // Buffer the message if not connected
      messageBufferRef.current.push(data);

      // Try to reconnect if not already attempting
      if (!isReconnecting && !isConnected) {
        connect();
      }
    }
  }, [isConnected, isReconnecting, connect]);

  const startSimulation = useCallback(async (config: any) => {
    const data = JSON.stringify({
      type: 'start_simulation',
      config: config,
      timestamp: new Date().toISOString()
    });

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(data);
    }
  }, []);

  const stopSimulation = useCallback(async (simulationId: string) => {
    const data = JSON.stringify({
      type: 'stop_simulation',
      simulation_id: simulationId,
      timestamp: new Date().toISOString()
    });

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(data);
    }
  }, []);

  const sendControlCommand = useCallback(async (control: string, value: any) => {
    const data = JSON.stringify({
      type: 'control',
      control: control,
      value: value,
      timestamp: new Date().toISOString()
    });

    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(data);
    }
  }, []);

  // Setup WebSocket connection on mount
  useEffect(() => {
    connect();

    // Setup heartbeat interval
    const heartbeatInterval = setInterval(() => {
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ type: 'ping' }));
      }
    }, 30000); // Send ping every 30 seconds

    return () => {
      clearInterval(heartbeatInterval);
      disconnect();
    };
  }, []); // Empty dependency array as callbacks are stable

  return {
    isConnected,
    isReconnecting,
    sendMessage,
    startSimulation,
    stopSimulation,
    sendControlCommand,
    sessionId: sessionIdRef.current
  };
}