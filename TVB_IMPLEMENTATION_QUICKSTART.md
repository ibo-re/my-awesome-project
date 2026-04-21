# TVB Integration - Implementation Quickstart Guide

## Overview

This guide provides step-by-step instructions to implement TVB (The Virtual Brain) integration with real-time streaming visualization in the Brain Assistant interface.

---

## Key Feature: Simultaneous Display

**Users will see TVB simulations displayed in real-time alongside AI responses in a unified interface:**

```
┌─────────────────────────────────────────────────┐
│         Brain Assistant Interface               │
│  ┌──────────────┐    ┌─────────────────────┐  │
│  │ Chat (40%)   │    │ 3D Brain (60%)      │  │
│  │              │    │                     │  │
│  │ AI: "Running │    │ [Real-time neural   │  │
│  │ simulation..."│    │  activity waves]    │  │
│  └──────────────┘    └─────────────────────┘  │
│         SIMULTANEOUS - REAL-TIME                │
└─────────────────────────────────────────────────┘
```

---

## Phase 1: Backend Setup (Week 1-2)

### Step 1: Install Dependencies

```bash
cd /home/ubuntu/neuron-analysis/backend

# Add to requirements.txt
echo "tvb-library>=2.10" >> requirements.txt
echo "tvb-rest-client>=2.10" >> requirements.txt
echo "websockets>=12.0" >> requirements.txt

# Install
pip install -r requirements.txt
```

### Step 2: Set Up TVB Docker Service

Create `/home/ubuntu/neuron-analysis/docker-compose.tvb.yml`:

```yaml
version: '3.8'

services:
  tvb-service:
    image: thevirtualbrain/tvb-run:2.10
    container_name: tvb-service
    ports:
      - "8080:8080"
    volumes:
      - tvb-data:/root/TVB
      - tvb-storage:/opt/tvb-storage
    environment:
      - TVB_USER_HOME=/root/TVB
      - TVB_STORAGE=/opt/tvb-storage
      - KEYCLOAK_CONFIG=false
      - TVB_MAX_MEMORY=8G
    networks:
      - neuron-analysis-network
    restart: unless-stopped

volumes:
  tvb-data:
  tvb-storage:

networks:
  neuron-analysis-network:
    external: true
```

Start TVB service:
```bash
docker-compose -f docker-compose.tvb.yml up -d
```

### Step 3: Create Database Models

Create `/home/ubuntu/neuron-analysis/database/models/tvb_models.py`:

```python
from sqlalchemy import Column, String, JSON, Float, Integer, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import UUID
from database.base import Base
import uuid
from datetime import datetime

class TvbConnectivity(Base):
    __tablename__ = "tvb_connectivity"

    connectivity_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mri_scan_id = Column(UUID(as_uuid=True), ForeignKey("mri_scans.scan_uid"))
    parcellation_scheme = Column(String(100))  # desikan-killiany-68, aal-90
    connectivity_matrix = Column(JSON)  # Weights between regions
    tract_lengths = Column(JSON)  # Physical distances
    region_labels = Column(JSON)  # List of region names
    region_centers = Column(JSON)  # 3D coordinates
    created_at = Column(DateTime, default=datetime.utcnow)
    quality_score = Column(Float)

class TvbSimulation(Base):
    __tablename__ = "tvb_simulations"

    simulation_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    study_id = Column(UUID(as_uuid=True), ForeignKey("studies.study_uid"))
    connectivity_id = Column(UUID(as_uuid=True), ForeignKey("tvb_connectivity.connectivity_id"))
    model_type = Column(String(50))  # jansen-rit, wilson-cowan
    model_parameters = Column(JSON)
    simulation_length = Column(Float)  # milliseconds
    integration_step = Column(Float)  # dt
    monitors = Column(JSON)  # EEG, fMRI, BOLD configs
    status = Column(String(20))  # pending/running/completed/failed
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    simulation_time = Column(Float)  # execution time in seconds

class TvbSimulationResult(Base):
    __tablename__ = "tvb_simulation_results"

    result_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    simulation_id = Column(UUID(as_uuid=True), ForeignKey("tvb_simulations.simulation_id"))
    monitor_type = Column(String(20))  # EEG, fMRI, BOLD
    time_series_path = Column(String(500))  # S3 path to HDF5 file
    time_points = Column(Integer)
    sampling_rate = Column(Float)
    data_shape = Column(JSON)
    summary_statistics = Column(JSON)
```

Run migration:
```bash
cd backend
alembic revision --autogenerate -m "Add TVB models"
alembic upgrade head
```

### Step 4: Create TVB Agent with Streaming

Create `/home/ubuntu/neuron-analysis/agents/tvb_simulation/agent.py`:

```python
from agents.base_agent import BaseAgent
import asyncio
import numpy as np
from typing import AsyncGenerator, Dict
import logging

logger = logging.getLogger(__name__)

class TVBSimulationAgent(BaseAgent):
    """TVB Simulation Agent with real-time streaming support"""

    def __init__(self):
        super().__init__()
        self.agent_name = "TVBSimulationAgent"

    async def stream_simulation(
        self,
        simulation_id: str
    ) -> AsyncGenerator[Dict, None]:
        """
        Stream simulation frames in real-time
        Yields frames at ~20-30 FPS for smooth visualization
        """
        try:
            # Load simulation configuration
            sim_config = await self._load_simulation_config(simulation_id)
            connectivity = await self._load_connectivity(sim_config["connectivity_id"])

            logger.info(f"Starting streaming simulation: {simulation_id}")

            # Initialize TVB simulator
            simulator = self._create_tvb_simulator(connectivity, sim_config)

            frame_count = 0
            last_yield_time = asyncio.get_event_loop().time()

            # Stream frames as simulation runs
            for time_point, data in simulator(simulation_length=sim_config["duration"]):
                # Calculate per-region activation
                region_activations = self._calculate_activations(data)

                # Calculate global metrics
                metrics = {
                    "meanActivity": float(np.mean(data)),
                    "synchrony": self._calculate_synchrony(data),
                    "dominantFrequency": self._calculate_dominant_frequency(data)
                }

                # Yield frame
                frame = {
                    "time": float(time_point),
                    "activations": region_activations,
                    "metrics": metrics
                }

                yield frame
                frame_count += 1

                # Control frame rate (~30 FPS)
                current_time = asyncio.get_event_loop().time()
                elapsed = current_time - last_yield_time
                if elapsed < 0.033:  # 30 FPS = 33ms per frame
                    await asyncio.sleep(0.033 - elapsed)
                last_yield_time = asyncio.get_event_loop().time()

            logger.info(f"Completed simulation {simulation_id}: {frame_count} frames")

        except Exception as e:
            logger.error(f"Error streaming simulation {simulation_id}: {str(e)}")
            raise

    def _calculate_activations(self, data: np.ndarray) -> Dict[str, float]:
        """Convert raw simulation data to normalized activations per region"""
        activations = {}

        # data shape: (time_points, state_vars, regions, modes)
        for region_idx in range(data.shape[2]):
            region_data = data[:, :, region_idx, :].mean()
            # Normalize to 0-1 range
            normalized = (region_data - data.min()) / (data.max() - data.min() + 1e-10)
            activations[f"region_{region_idx}"] = float(normalized)

        return activations

    def _calculate_synchrony(self, data: np.ndarray) -> float:
        """Calculate global synchronization index"""
        # Simple correlation-based synchrony
        return float(np.corrcoef(data.mean(axis=(1, 3)).T).mean())

    def _calculate_dominant_frequency(self, data: np.ndarray) -> float:
        """Calculate dominant frequency from FFT"""
        from scipy.fft import fft, fftfreq

        signal = data.mean(axis=(1, 2, 3))
        fft_vals = np.abs(fft(signal))
        freqs = fftfreq(len(signal), d=0.001)  # 1ms sampling

        peak_idx = np.argmax(fft_vals[:len(fft_vals)//2])
        return float(abs(freqs[peak_idx]))

    def _create_tvb_simulator(self, connectivity, config):
        """Initialize TVB simulator (placeholder - implement with tvb-library)"""
        # TODO: Implement actual TVB simulator initialization
        # from tvb.simulator.lab import simulator, models, coupling, integrators, monitors
        pass

    async def _load_simulation_config(self, simulation_id: str) -> Dict:
        """Load simulation configuration from database"""
        # TODO: Implement database lookup
        return {
            "connectivity_id": "placeholder",
            "model": "jansen-rit",
            "duration": 10000,
            "parameters": {}
        }

    async def _load_connectivity(self, connectivity_id: str) -> Dict:
        """Load connectivity matrix from database"""
        # TODO: Implement database lookup
        return {}
```

### Step 5: Create WebSocket Endpoint

Create `/home/ubuntu/neuron-analysis/backend/app/api/v1/brain_assistant_ws.py`:

```python
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from typing import Dict
import asyncio
import json
import logging
from agents.tvb_simulation.agent import TVBSimulationAgent
from agents.diagnostic.agent import DiagnosticAgent

router = APIRouter()
logger = logging.getLogger(__name__)

class BrainAssistantConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket
        logger.info(f"WebSocket connected: {session_id}")

    def disconnect(self, session_id: str):
        self.active_connections.pop(session_id, None)
        logger.info(f"WebSocket disconnected: {session_id}")

    async def send_message(self, session_id: str, message: dict):
        websocket = self.active_connections.get(session_id)
        if websocket:
            await websocket.send_json(message)

manager = BrainAssistantConnectionManager()

@router.websocket("/ws/brain-assistant/{session_id}")
async def brain_assistant_websocket(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for Brain Assistant
    Handles both AI responses and TVB simulation streaming
    """
    await manager.connect(websocket, session_id)

    try:
        while True:
            # Receive user message
            data = await websocket.receive_json()
            user_message = data.get("message", "")

            # Process with AI and TVB
            await process_brain_assistant_query(
                session_id=session_id,
                message=user_message,
                websocket_manager=manager
            )

    except WebSocketDisconnect:
        manager.disconnect(session_id)
    except Exception as e:
        logger.error(f"WebSocket error for {session_id}: {str(e)}")
        manager.disconnect(session_id)

async def process_brain_assistant_query(
    session_id: str,
    message: str,
    websocket_manager: BrainAssistantConnectionManager
):
    """Process user query with AI agents and TVB simulation"""

    # Initialize agents
    diagnostic_agent = DiagnosticAgent()
    tvb_agent = TVBSimulationAgent()

    # Step 1: Stream AI diagnostic response
    await websocket_manager.send_message(session_id, {
        "type": "ai_message",
        "content": "Analyzing your request...",
        "isStreaming": True
    })

    # Simulate AI streaming (replace with actual agent)
    ai_response = "Based on the MRI analysis, I detected abnormal patterns. Running brain simulation..."
    for i in range(0, len(ai_response), 10):
        chunk = ai_response[i:i+10]
        await websocket_manager.send_message(session_id, {
            "type": "ai_message",
            "content": chunk,
            "isStreaming": True
        })
        await asyncio.sleep(0.05)

    # Step 2: Determine if simulation is needed
    needs_simulation = "simulat" in message.lower() or "brain" in message.lower()

    if needs_simulation:
        # Step 3: Start TVB simulation
        simulation_id = "sim_" + session_id

        # Send connectivity data for visualization
        connectivity_data = {
            "regions": [
                {"id": "region_0", "name": "Left Hippocampus", "position": [-30, -10, -20], "color": "#3498db"},
                {"id": "region_1", "name": "Right Hippocampus", "position": [30, -10, -20], "color": "#3498db"},
                {"id": "region_2", "name": "Left Amygdala", "position": [-25, 0, -15], "color": "#e74c3c"},
                {"id": "region_3", "name": "Right Amygdala", "position": [25, 0, -15], "color": "#e74c3c"},
            ],
            "connections": [
                {"source": "region_0", "target": "region_1", "weight": 0.8},
                {"source": "region_0", "target": "region_2", "weight": 0.6},
                {"source": "region_1", "target": "region_3", "weight": 0.6},
                {"source": "region_2", "target": "region_3", "weight": 0.7},
            ]
        }

        await websocket_manager.send_message(session_id, {
            "type": "simulation_start",
            "simulationId": simulation_id,
            "connectivity": connectivity_data,
            "config": {
                "model": "jansen-rit",
                "duration": 10000,
                "samplingRate": 1000
            }
        })

        # Step 4: Stream simulation frames
        async for frame in tvb_agent.stream_simulation(simulation_id):
            await websocket_manager.send_message(session_id, {
                "type": "simulation_frame",
                "simulationId": simulation_id,
                "timePoint": frame["time"],
                "regionActivations": frame["activations"],
                "globalMetrics": frame["metrics"]
            })

            # Send progress
            progress = (frame["time"] / 10000) * 100
            await websocket_manager.send_message(session_id, {
                "type": "simulation_progress",
                "simulationId": simulation_id,
                "progress": progress,
                "currentTime": frame["time"]
            })

        # Step 5: Simulation complete
        await websocket_manager.send_message(session_id, {
            "type": "simulation_complete",
            "simulationId": simulation_id,
            "results": {
                "timeSeriesUrl": f"/api/v1/simulations/{simulation_id}/download",
                "diagnosticInsights": [
                    "Elevated theta band activity in hippocampus",
                    "Increased synchrony between amygdala and hippocampus",
                    "Epileptiform patterns detected"
                ]
            }
        })

        # Step 6: AI analyzes results
        await websocket_manager.send_message(session_id, {
            "type": "ai_message",
            "content": "Simulation complete. Results show elevated excitability in temporal regions, suggesting high epilepsy risk.",
            "isStreaming": False
        })
```

Register WebSocket router in main app:

```python
# backend/app/main.py
from app.api.v1 import brain_assistant_ws

app.include_router(
    brain_assistant_ws.router,
    tags=["WebSocket"]
)
```

---

## Phase 2: Frontend Setup (Week 3-4)

### Step 1: Install Dependencies

```bash
cd /home/ubuntu/neuron-analysis/frontend

# Install required packages
npm install three @react-three/fiber @react-three/drei
npm install @types/three
```

### Step 2: Create Brain Assistant Page

Create `/home/ubuntu/neuron-analysis/frontend/src/app/(dashboard)/brain-assistant/page.tsx`:

```typescript
'use client';

import { useState } from 'react';
import { BrainAssistantLayout } from './components/BrainAssistantLayout';
import { useBrainAssistantWebSocket } from '@/hooks/useBrainAssistantWebSocket';

export default function BrainAssistantPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [activeSimulation, setActiveSimulation] = useState<SimulationState | null>(null);

  const { sendMessage, isConnected } = useBrainAssistantWebSocket({
    onAiMessage: (msg) => {
      setMessages(prev => [...prev, { role: 'assistant', content: msg.content }]);
    },
    onSimulationStart: (sim) => {
      setActiveSimulation({
        id: sim.simulationId,
        status: 'running',
        connectivity: sim.connectivity,
        config: sim.config,
        frames: [],
        progress: 0
      });
    },
    onSimulationFrame: (frame) => {
      setActiveSimulation(prev => prev ? {
        ...prev,
        frames: [...prev.frames, frame]
      } : null);
    },
    onSimulationProgress: (progress) => {
      setActiveSimulation(prev => prev ? { ...prev, progress: progress.progress } : null);
    },
    onSimulationComplete: (result) => {
      setActiveSimulation(prev => prev ? {
        ...prev,
        status: 'completed',
        results: result.results
      } : null);
    }
  });

  const handleUserMessage = async (content: string) => {
    setMessages(prev => [...prev, { role: 'user', content }]);
    await sendMessage(content);
  };

  return (
    <BrainAssistantLayout
      messages={messages}
      simulation={activeSimulation}
      onSendMessage={handleUserMessage}
      isConnected={isConnected}
    />
  );
}
```

### Step 3: Create WebSocket Hook

Create `/home/ubuntu/neuron-analysis/frontend/src/hooks/useBrainAssistantWebSocket.ts`:

```typescript
import { useEffect, useRef, useState } from 'react';

interface WebSocketCallbacks {
  onAiMessage: (msg: any) => void;
  onSimulationStart: (sim: any) => void;
  onSimulationFrame: (frame: any) => void;
  onSimulationProgress: (progress: any) => void;
  onSimulationComplete: (result: any) => void;
}

export function useBrainAssistantWebSocket(callbacks: WebSocketCallbacks) {
  const [isConnected, setIsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const sessionId = useRef(Math.random().toString(36).substring(7));

  useEffect(() => {
    // Connect to WebSocket
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/brain-assistant/${sessionId.current}`;

    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      console.log('WebSocket connected');
      setIsConnected(true);
    };

    ws.onmessage = (event) => {
      const message = JSON.parse(event.data);

      switch (message.type) {
        case 'ai_message':
          callbacks.onAiMessage(message);
          break;
        case 'simulation_start':
          callbacks.onSimulationStart(message);
          break;
        case 'simulation_frame':
          callbacks.onSimulationFrame(message);
          break;
        case 'simulation_progress':
          callbacks.onSimulationProgress(message);
          break;
        case 'simulation_complete':
          callbacks.onSimulationComplete(message);
          break;
      }
    };

    ws.onerror = (error) => {
      console.error('WebSocket error:', error);
    };

    ws.onclose = () => {
      console.log('WebSocket disconnected');
      setIsConnected(false);
    };

    return () => {
      ws.close();
    };
  }, []);

  const sendMessage = async (message: string) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ message }));
    }
  };

  return { sendMessage, isConnected };
}
```

### Step 4: Complete Implementation

For complete frontend components (ChatPanel, BrainVisualizationPanel, RealTimeBrainSimulation), refer to:
- [BRAIN_ASSISTANT_TVB_INTEGRATION.md](/home/ubuntu/neuron-analysis/BRAIN_ASSISTANT_TVB_INTEGRATION.md)

---

## Testing

### Test WebSocket Connection

```bash
# Terminal 1: Start backend
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: Start frontend
cd frontend
npm run dev

# Terminal 3: Test WebSocket
python -c "
import asyncio
import websockets
import json

async def test():
    uri = 'ws://localhost:8000/ws/brain-assistant/test123'
    async with websockets.connect(uri) as websocket:
        await websocket.send(json.dumps({'message': 'Run brain simulation'}))
        while True:
            response = await websocket.recv()
            print(json.loads(response))

asyncio.run(test())
"
```

### Test Simulation Streaming

1. Open browser: `http://localhost:3000/brain-assistant`
2. Type: "Run brain simulation for epilepsy analysis"
3. Verify:
   - AI messages appear in left panel
   - 3D brain loads in right panel
   - Regions pulse with neural activity
   - Progress bar updates
   - Metrics display (synchrony, frequency)

---

## Production Deployment

### Update docker-compose.yml

```yaml
services:
  backend:
    environment:
      - ENABLE_WEBSOCKETS=true
      - TVB_STREAMING_ENABLED=true
      - TVB_SERVICE_URL=http://tvb-service:8080
      - MAX_SIMULATION_STREAM_RATE=30
```

### Nginx Configuration (for WebSocket proxy)

```nginx
location /ws/ {
    proxy_pass http://backend:8000;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
}
```

---

## Next Steps

1. Implement actual TVB simulator integration (replace placeholders)
2. Add connectivity extraction from real MRI scans
3. Implement multiple neural mass models
4. Add parameter exploration interface
5. Create comparison with real EEG data
6. Add recording/playback of simulations

---

## Support

For detailed architecture, see:
- [TVB_INTEGRATION_ARCHITECTURE.md](/home/ubuntu/neuron-analysis/TVB_INTEGRATION_ARCHITECTURE.md)
- [BRAIN_ASSISTANT_TVB_INTEGRATION.md](/home/ubuntu/neuron-analysis/BRAIN_ASSISTANT_TVB_INTEGRATION.md)

**Key Documentation**:
- TVB Official Docs: https://docs.thevirtualbrain.org
- TVB REST API: https://docs.thevirtualbrain.org/api/tvb.interfaces.rest.client.html
- Three.js: https://threejs.org/docs/
- React Three Fiber: https://docs.pmnd.rs/react-three-fiber/

**Status**: Ready for Implementation
**Priority**: High - Core Feature
**Timeline**: 8-12 weeks for full implementation
