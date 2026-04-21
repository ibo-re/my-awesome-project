# Brain Assistant + TVB Real-Time Integration

## Overview

This document details the integration of TVB (The Virtual Brain) simulations directly into the Brain Assistant interface, enabling **simultaneous display** of AI diagnostic responses alongside **real-time 3D brain simulations**.

---

## Architecture: Real-Time Simulation Display

### User Experience Flow

```
User asks: "Analyze this patient's epilepsy risk"
    ↓
┌─────────────────────────────────────────────────────────────┐
│             Brain Assistant Interface                        │
│  ┌──────────────────────┐  ┌──────────────────────────────┐│
│  │   Chat Panel         │  │  3D Brain Visualization      ││
│  │   (Left Side)        │  │  (Right Side)                ││
│  │                      │  │                              ││
│  │ 🤖 AI: Analyzing...  │  │  [3D Brain Loading...]       ││
│  │                      │  │                              ││
│  │ 🤖 AI: Based on the  │  │  [Brain appears with         ││
│  │ MRI segmentation,    │  │   highlighted regions]       ││
│  │ I detected abnormal  │  │                              ││
│  │ hippocampal volume   │  │  [Connections light up]      ││
│  │                      │  │                              ││
│  │ 🧠 Running TVB       │  │  [Simulation starts:         ││
│  │ simulation...        │  │   Neural activity waves      ││
│  │                      │  │   propagating in real-time]  ││
│  │                      │  │                              ││
│  │ 🤖 AI: Simulation    │  │  [Shows abnormal spike       ││
│  │ shows elevated       │  │   pattern in temporal lobe]  ││
│  │ excitability in the  │  │                              ││
│  │ left temporal lobe   │  │  [Regions pulse with         ││
│  │                      │  │   activity levels]           ││
│  │                      │  │                              ││
│  │ 📊 Epilepsy Risk: 78%│  │  [Compare: Real vs Simulated││
│  │                      │  │   EEG overlay]               ││
│  └──────────────────────┘  └──────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

---

## Technical Architecture

### 1. WebSocket Communication for Real-Time Updates

```
Frontend (Brain Assistant)
    │
    │ WebSocket Connection
    │
    ▼
Backend (FastAPI WebSocket)
    │
    ├─► AI Diagnostic Agent (generates text responses)
    │   │
    │   └─► Triggers TVB Simulation Agent
    │
    ├─► TVB Simulation Agent (runs simulation)
    │   │
    │   ├─► Streams simulation progress
    │   ├─► Streams time-series data
    │   └─► Streams visualization updates
    │
    └─► WebSocket sends updates:
        ├─► Type: "ai_message" → Chat panel
        ├─► Type: "simulation_start" → 3D viewer
        ├─► Type: "simulation_progress" → Progress bar
        ├─► Type: "simulation_frame" → 3D animation
        └─► Type: "simulation_complete" → Final results
```

### 2. Message Types (WebSocket Protocol)

```typescript
// Message type definitions
type WebSocketMessage =
  | AiMessageUpdate
  | SimulationStartUpdate
  | SimulationProgressUpdate
  | SimulationFrameUpdate
  | SimulationCompleteUpdate
  | ErrorUpdate;

interface AiMessageUpdate {
  type: "ai_message";
  content: string;
  isStreaming: boolean;
  metadata?: {
    confidence: number;
    sources: string[];
  };
}

interface SimulationStartUpdate {
  type: "simulation_start";
  simulationId: string;
  connectivity: {
    regions: Array<{
      id: string;
      name: string;
      position: [number, number, number];
      color: string;
    }>;
    connections: Array<{
      source: string;
      target: string;
      weight: number;
    }>;
  };
  config: {
    model: string;
    duration: number;
    samplingRate: number;
  };
}

interface SimulationProgressUpdate {
  type: "simulation_progress";
  simulationId: string;
  progress: number; // 0-100
  currentTime: number; // ms
  estimatedTimeRemaining: number; // seconds
}

interface SimulationFrameUpdate {
  type: "simulation_frame";
  simulationId: string;
  timePoint: number;
  regionActivations: Record<string, number>; // region_id -> activation level
  globalMetrics?: {
    meanActivity: number;
    synchrony: number;
    dominantFrequency: number;
  };
}

interface SimulationCompleteUpdate {
  type: "simulation_complete";
  simulationId: string;
  results: {
    timeSeriesUrl: string;
    comparisonMetrics?: {
      correlation: number;
      spectralSimilarity: number;
      spikePatternMatch: number;
    };
    diagnosticInsights: string[];
  };
}
```

---

## Frontend Implementation

### File Structure

```
frontend/src/
├── app/(dashboard)/brain-assistant/
│   ├── page.tsx                          # Main brain assistant page
│   └── components/
│       ├── BrainAssistantLayout.tsx      # Split layout (chat + 3D)
│       ├── ChatPanel.tsx                 # Left: AI chat interface
│       ├── BrainVisualizationPanel.tsx   # Right: 3D brain + simulation
│       └── SimulationControls.tsx        # Playback controls
│
├── components/tvb/
│   ├── RealTimeBrainSimulation.tsx       # Main 3D simulation component
│   ├── BrainNetworkRenderer.tsx          # Three.js brain network
│   ├── ActivityWaveAnimation.tsx         # Neural activity waves
│   ├── RegionActivityIndicator.tsx       # Per-region activity bars
│   └── ComparisonOverlay.tsx             # Real vs simulated overlay
│
├── hooks/
│   ├── useBrainAssistantWebSocket.ts     # WebSocket connection
│   ├── useSimulationStream.ts            # Simulation data streaming
│   └── use3DBrainAnimation.ts            # Animation control
│
└── lib/
    ├── tvbWebSocket.ts                   # WebSocket client
    └── brainVisualizationEngine.ts       # Three.js engine
```

### 1. Main Brain Assistant Page

**Location**: `/frontend/src/app/(dashboard)/brain-assistant/page.tsx`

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
        frames: []
      });
    },
    onSimulationFrame: (frame) => {
      setActiveSimulation(prev => prev ? {
        ...prev,
        frames: [...prev.frames, frame]
      } : null);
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

### 2. Brain Assistant Layout (Split View)

**Location**: `/frontend/src/app/(dashboard)/brain-assistant/components/BrainAssistantLayout.tsx`

```typescript
'use client';

import { ChatPanel } from './ChatPanel';
import { BrainVisualizationPanel } from './BrainVisualizationPanel';
import { ResizablePanel } from '@/components/ui/resizable';

interface Props {
  messages: ChatMessage[];
  simulation: SimulationState | null;
  onSendMessage: (content: string) => void;
  isConnected: boolean;
}

export function BrainAssistantLayout({
  messages,
  simulation,
  onSendMessage,
  isConnected
}: Props) {
  return (
    <div className="h-screen flex">
      {/* Left Panel: Chat Interface */}
      <ResizablePanel
        defaultSize={40}
        minSize={30}
        maxSize={60}
        className="border-r"
      >
        <ChatPanel
          messages={messages}
          onSendMessage={onSendMessage}
          isConnected={isConnected}
          hasActiveSimulation={!!simulation}
        />
      </ResizablePanel>

      {/* Right Panel: 3D Brain Visualization */}
      <ResizablePanel
        defaultSize={60}
        minSize={40}
        maxSize={70}
      >
        <BrainVisualizationPanel
          simulation={simulation}
        />
      </ResizablePanel>
    </div>
  );
}
```

### 3. Chat Panel Component

**Location**: `/frontend/src/app/(dashboard)/brain-assistant/components/ChatPanel.tsx`

```typescript
'use client';

import { useRef, useEffect } from 'react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Avatar } from '@/components/ui/avatar';
import { Brain, User, Activity } from 'lucide-react';
import ReactMarkdown from 'react-markdown';

interface Props {
  messages: ChatMessage[];
  onSendMessage: (content: string) => void;
  isConnected: boolean;
  hasActiveSimulation: boolean;
}

export function ChatPanel({
  messages,
  onSendMessage,
  isConnected,
  hasActiveSimulation
}: Props) {
  const [input, setInput] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = () => {
    if (input.trim()) {
      onSendMessage(input.trim());
      setInput('');
    }
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="p-4 border-b bg-gradient-to-r from-blue-500 to-purple-600">
        <div className="flex items-center gap-3">
          <Brain className="w-8 h-8 text-white" />
          <div>
            <h1 className="text-xl font-bold text-white">Brain Assistant</h1>
            <p className="text-sm text-blue-100">
              {isConnected ? '● Connected' : '○ Disconnected'}
              {hasActiveSimulation && ' • Simulation Running'}
            </p>
          </div>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.map((msg, idx) => (
          <div
            key={idx}
            className={`flex gap-3 ${
              msg.role === 'user' ? 'justify-end' : 'justify-start'
            }`}
          >
            {msg.role === 'assistant' && (
              <Avatar className="w-10 h-10 bg-gradient-to-br from-blue-400 to-purple-500">
                <Brain className="w-6 h-6 text-white" />
              </Avatar>
            )}

            <div
              className={`max-w-[70%] rounded-lg p-4 ${
                msg.role === 'user'
                  ? 'bg-blue-600 text-white'
                  : 'bg-gray-100 text-gray-900 dark:bg-gray-800 dark:text-gray-100'
              }`}
            >
              {msg.role === 'assistant' ? (
                <ReactMarkdown className="prose prose-sm dark:prose-invert">
                  {msg.content}
                </ReactMarkdown>
              ) : (
                <p>{msg.content}</p>
              )}

              {/* Show simulation indicator in AI messages */}
              {msg.simulationId && (
                <div className="mt-2 pt-2 border-t border-gray-200 dark:border-gray-700">
                  <div className="flex items-center gap-2 text-xs text-gray-600 dark:text-gray-400">
                    <Activity className="w-4 h-4" />
                    <span>Running TVB Simulation</span>
                  </div>
                </div>
              )}
            </div>

            {msg.role === 'user' && (
              <Avatar className="w-10 h-10 bg-gradient-to-br from-green-400 to-blue-500">
                <User className="w-6 h-6 text-white" />
              </Avatar>
            )}
          </div>
        ))}
        <div ref={messagesEndRef} />
      </div>

      {/* Input Area */}
      <div className="p-4 border-t bg-gray-50 dark:bg-gray-900">
        <div className="flex gap-2">
          <Textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSubmit();
              }
            }}
            placeholder="Ask about patient diagnostics, request simulations..."
            className="flex-1 resize-none"
            rows={3}
          />
          <Button
            onClick={handleSubmit}
            disabled={!isConnected || !input.trim()}
            className="self-end"
          >
            Send
          </Button>
        </div>

        {/* Quick Actions */}
        <div className="mt-2 flex flex-wrap gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setInput('Analyze this patient\'s epilepsy risk')}
          >
            Analyze Epilepsy Risk
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => setInput('Run brain connectivity simulation')}
          >
            Run Simulation
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => setInput('Compare simulated vs real EEG data')}
          >
            Compare EEG
          </Button>
        </div>
      </div>
    </div>
  );
}
```

### 4. Brain Visualization Panel (Right Side)

**Location**: `/frontend/src/app/(dashboard)/brain-assistant/components/BrainVisualizationPanel.tsx`

```typescript
'use client';

import { RealTimeBrainSimulation } from '@/components/tvb/RealTimeBrainSimulation';
import { SimulationControls } from './SimulationControls';
import { Card } from '@/components/ui/card';
import { Brain, Activity, Zap } from 'lucide-react';

interface Props {
  simulation: SimulationState | null;
}

export function BrainVisualizationPanel({ simulation }: Props) {
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [isPaused, setIsPaused] = useState(false);
  const [showConnections, setShowConnections] = useState(true);

  if (!simulation) {
    return (
      <div className="h-full flex items-center justify-center bg-gradient-to-br from-gray-900 to-gray-800">
        <div className="text-center space-y-4">
          <Brain className="w-24 h-24 mx-auto text-gray-600 animate-pulse" />
          <h2 className="text-2xl font-bold text-gray-400">
            Waiting for Simulation
          </h2>
          <p className="text-gray-500">
            Ask the AI assistant to analyze patient data or run a simulation
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-gray-900">
      {/* Header with Simulation Info */}
      <div className="p-4 border-b border-gray-700 bg-gray-800">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Activity className="w-6 h-6 text-blue-400" />
            <div>
              <h2 className="text-lg font-semibold text-white">
                TVB Simulation
              </h2>
              <p className="text-sm text-gray-400">
                {simulation.config.model} • {simulation.config.duration}ms
              </p>
            </div>
          </div>

          {/* Real-time Metrics */}
          <div className="flex gap-4 text-sm">
            <div>
              <span className="text-gray-400">Progress:</span>
              <span className="ml-2 text-white font-mono">
                {simulation.progress.toFixed(0)}%
              </span>
            </div>
            <div>
              <span className="text-gray-400">Time:</span>
              <span className="ml-2 text-white font-mono">
                {simulation.currentTime.toFixed(0)}ms
              </span>
            </div>
          </div>
        </div>

        {/* Progress Bar */}
        <div className="mt-3 h-2 bg-gray-700 rounded-full overflow-hidden">
          <div
            className="h-full bg-gradient-to-r from-blue-500 to-purple-500 transition-all duration-300"
            style={{ width: `${simulation.progress}%` }}
          />
        </div>
      </div>

      {/* 3D Visualization */}
      <div className="flex-1 relative">
        <RealTimeBrainSimulation
          connectivity={simulation.connectivity}
          frames={simulation.frames}
          playbackSpeed={playbackSpeed}
          isPaused={isPaused}
          showConnections={showConnections}
        />

        {/* Overlay: Live Metrics */}
        <Card className="absolute top-4 right-4 p-4 bg-black/70 backdrop-blur border-gray-700">
          <div className="space-y-2 text-sm">
            <div className="flex items-center gap-2">
              <Zap className="w-4 h-4 text-yellow-400" />
              <span className="text-gray-300">Mean Activity:</span>
              <span className="text-white font-mono">
                {simulation.frames[simulation.frames.length - 1]?.globalMetrics?.meanActivity.toFixed(2) || '--'}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-green-400" />
              <span className="text-gray-300">Synchrony:</span>
              <span className="text-white font-mono">
                {simulation.frames[simulation.frames.length - 1]?.globalMetrics?.synchrony.toFixed(2) || '--'}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <Brain className="w-4 h-4 text-blue-400" />
              <span className="text-gray-300">Dominant Freq:</span>
              <span className="text-white font-mono">
                {simulation.frames[simulation.frames.length - 1]?.globalMetrics?.dominantFrequency.toFixed(1) || '--'} Hz
              </span>
            </div>
          </div>
        </Card>
      </div>

      {/* Playback Controls */}
      <div className="p-4 border-t border-gray-700 bg-gray-800">
        <SimulationControls
          isPaused={isPaused}
          onTogglePause={() => setIsPaused(!isPaused)}
          playbackSpeed={playbackSpeed}
          onSpeedChange={setPlaybackSpeed}
          showConnections={showConnections}
          onToggleConnections={() => setShowConnections(!showConnections)}
        />
      </div>
    </div>
  );
}
```

### 5. Real-Time Brain Simulation Component

**Location**: `/frontend/src/components/tvb/RealTimeBrainSimulation.tsx`

```typescript
'use client';

import { useRef, useEffect, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, PerspectiveCamera, Text } from '@react-three/drei';
import * as THREE from 'three';

interface Props {
  connectivity: ConnectivityData;
  frames: SimulationFrame[];
  playbackSpeed: number;
  isPaused: boolean;
  showConnections: boolean;
}

export function RealTimeBrainSimulation({
  connectivity,
  frames,
  playbackSpeed,
  isPaused,
  showConnections
}: Props) {
  const [currentFrameIndex, setCurrentFrameIndex] = useState(0);

  useEffect(() => {
    if (isPaused || frames.length === 0) return;

    const interval = setInterval(() => {
      setCurrentFrameIndex(prev =>
        prev < frames.length - 1 ? prev + 1 : prev
      );
    }, 50 / playbackSpeed); // Update every 50ms adjusted by speed

    return () => clearInterval(interval);
  }, [frames.length, isPaused, playbackSpeed]);

  const currentFrame = frames[currentFrameIndex];

  return (
    <Canvas className="w-full h-full">
      <PerspectiveCamera makeDefault position={[0, 0, 300]} />
      <OrbitControls enableDamping dampingFactor={0.05} />

      {/* Lighting */}
      <ambientLight intensity={0.5} />
      <pointLight position={[100, 100, 100]} intensity={1} />
      <pointLight position={[-100, -100, -100]} intensity={0.5} />

      {/* Brain Regions */}
      {connectivity.regions.map((region) => (
        <BrainRegion
          key={region.id}
          region={region}
          activation={currentFrame?.regionActivations[region.id] || 0}
        />
      ))}

      {/* Connections */}
      {showConnections && connectivity.connections.map((conn, idx) => (
        <BrainConnection
          key={idx}
          sourcePos={connectivity.regions.find(r => r.id === conn.source)?.position}
          targetPos={connectivity.regions.find(r => r.id === conn.target)?.position}
          weight={conn.weight}
          sourceActivation={currentFrame?.regionActivations[conn.source] || 0}
          targetActivation={currentFrame?.regionActivations[conn.target] || 0}
        />
      ))}
    </Canvas>
  );
}

// Brain Region Component (Sphere with pulsing activation)
function BrainRegion({ region, activation }: { region: Region; activation: number }) {
  const meshRef = useRef<THREE.Mesh>(null);

  useFrame(() => {
    if (meshRef.current) {
      // Scale based on activation
      const scale = 1 + activation * 0.5;
      meshRef.current.scale.setScalar(scale);

      // Color based on activation (blue -> red)
      const color = new THREE.Color();
      color.setHSL(0.6 - activation * 0.6, 1, 0.5);
      (meshRef.current.material as THREE.MeshStandardMaterial).color = color;
      (meshRef.current.material as THREE.MeshStandardMaterial).emissive = color;
      (meshRef.current.material as THREE.MeshStandardMaterial).emissiveIntensity = activation;
    }
  });

  return (
    <group position={region.position}>
      <mesh ref={meshRef}>
        <sphereGeometry args={[3, 32, 32]} />
        <meshStandardMaterial
          color={region.color}
          transparent
          opacity={0.8}
        />
      </mesh>
      <Text
        position={[0, 5, 0]}
        fontSize={2}
        color="white"
        anchorX="center"
        anchorY="middle"
      >
        {region.name}
      </Text>
    </group>
  );
}

// Brain Connection Component (Line with flowing particles)
function BrainConnection({
  sourcePos,
  targetPos,
  weight,
  sourceActivation,
  targetActivation
}: {
  sourcePos?: [number, number, number];
  targetPos?: [number, number, number];
  weight: number;
  sourceActivation: number;
  targetActivation: number;
}) {
  if (!sourcePos || !targetPos) return null;

  const lineRef = useRef<THREE.Line>(null);
  const avgActivation = (sourceActivation + targetActivation) / 2;

  // Create curved line
  const curve = new THREE.QuadraticBezierCurve3(
    new THREE.Vector3(...sourcePos),
    new THREE.Vector3(
      (sourcePos[0] + targetPos[0]) / 2,
      (sourcePos[1] + targetPos[1]) / 2 + 20,
      (sourcePos[2] + targetPos[2]) / 2
    ),
    new THREE.Vector3(...targetPos)
  );

  const points = curve.getPoints(50);
  const geometry = new THREE.BufferGeometry().setFromPoints(points);

  return (
    <line ref={lineRef} geometry={geometry}>
      <lineBasicMaterial
        color={new THREE.Color().setHSL(0.6 - avgActivation * 0.6, 1, 0.5)}
        linewidth={weight * 2}
        transparent
        opacity={0.3 + avgActivation * 0.7}
      />
    </line>
  );
}
```

---

## Backend Implementation

### 1. WebSocket Endpoint

**Location**: `/backend/app/api/v1/brain_assistant_ws.py`

```python
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict
import asyncio
import json

router = APIRouter()

class BrainAssistantConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket

    def disconnect(self, session_id: str):
        self.active_connections.pop(session_id, None)

    async def send_message(self, session_id: str, message: dict):
        websocket = self.active_connections.get(session_id)
        if websocket:
            await websocket.send_json(message)

manager = BrainAssistantConnectionManager()

@router.websocket("/ws/brain-assistant/{session_id}")
async def brain_assistant_websocket(websocket: WebSocket, session_id: str):
    await manager.connect(websocket, session_id)

    try:
        while True:
            # Receive user message
            data = await websocket.receive_json()
            user_message = data.get("message")

            # Process with orchestrator
            await process_brain_assistant_query(
                session_id=session_id,
                message=user_message,
                websocket_manager=manager
            )

    except WebSocketDisconnect:
        manager.disconnect(session_id)

async def process_brain_assistant_query(
    session_id: str,
    message: str,
    websocket_manager: BrainAssistantConnectionManager
):
    """Process user query with AI agents and TVB simulation"""

    # Step 1: AI Diagnostic Agent responds
    await websocket_manager.send_message(session_id, {
        "type": "ai_message",
        "content": "Analyzing patient data...",
        "isStreaming": True
    })

    # Get AI response (streaming)
    async for chunk in diagnostic_agent.stream_response(message):
        await websocket_manager.send_message(session_id, {
            "type": "ai_message",
            "content": chunk,
            "isStreaming": True
        })

    # Step 2: Determine if simulation is needed
    needs_simulation = await should_run_simulation(message)

    if needs_simulation:
        # Step 3: Extract patient context
        patient_id, study_id = await extract_context(session_id)

        # Step 4: Get connectivity
        connectivity_id = await get_or_create_connectivity(study_id)

        # Step 5: Start TVB simulation
        simulation_id = await tvb_agent.create_simulation(
            connectivity_id=connectivity_id,
            model="jansen-rit",
            duration=10000  # 10 seconds
        )

        # Send simulation start
        await websocket_manager.send_message(session_id, {
            "type": "simulation_start",
            "simulationId": simulation_id,
            "connectivity": await get_connectivity_viz_data(connectivity_id),
            "config": {
                "model": "jansen-rit",
                "duration": 10000,
                "samplingRate": 1000
            }
        })

        # Step 6: Stream simulation frames
        async for frame in tvb_agent.stream_simulation(simulation_id):
            await websocket_manager.send_message(session_id, {
                "type": "simulation_frame",
                "simulationId": simulation_id,
                "timePoint": frame["time"],
                "regionActivations": frame["activations"],
                "globalMetrics": frame["metrics"]
            })

            # Update progress
            progress = (frame["time"] / 10000) * 100
            await websocket_manager.send_message(session_id, {
                "type": "simulation_progress",
                "simulationId": simulation_id,
                "progress": progress,
                "currentTime": frame["time"]
            })

        # Step 7: Simulation complete
        results = await tvb_agent.get_results(simulation_id)

        await websocket_manager.send_message(session_id, {
            "type": "simulation_complete",
            "simulationId": simulation_id,
            "results": results
        })

        # Step 8: AI analyzes simulation results
        analysis = await diagnostic_agent.analyze_simulation_results(results)

        await websocket_manager.send_message(session_id, {
            "type": "ai_message",
            "content": analysis,
            "isStreaming": False,
            "metadata": {
                "simulationId": simulation_id
            }
        })
```

### 2. TVB Agent with Streaming Support

**Location**: `/agents/tvb_simulation/agent.py`

```python
from agents.base_agent import BaseAgent
import asyncio
import numpy as np
from tvb.simulator.lab import *

class TVBSimulationAgent(BaseAgent):
    """TVB Simulation Agent with real-time streaming"""

    async def stream_simulation(self, simulation_id: str):
        """Stream simulation frames in real-time"""

        # Load simulation config
        sim_config = await self.db.get_simulation_config(simulation_id)
        connectivity_data = await self.db.get_connectivity(sim_config.connectivity_id)

        # Initialize TVB simulator
        simulator = self._create_simulator(connectivity_data, sim_config)

        # Stream frames as simulation runs
        for time_point, data in simulator(simulation_length=sim_config.duration):
            # Calculate per-region activation
            region_activations = self._calculate_activations(data)

            # Calculate global metrics
            metrics = {
                "meanActivity": float(np.mean(data)),
                "synchrony": self._calculate_synchrony(data),
                "dominantFrequency": self._calculate_dominant_frequency(data)
            }

            # Yield frame
            yield {
                "time": float(time_point),
                "activations": region_activations,
                "metrics": metrics,
                "rawData": data.tolist()
            }

            # Small delay for real-time feel
            await asyncio.sleep(0.05)

    def _calculate_activations(self, data: np.ndarray) -> Dict[str, float]:
        """Convert raw simulation data to normalized activations per region"""
        # data shape: (time_points, state_vars, regions, modes)

        activations = {}
        for region_idx in range(data.shape[2]):
            # Take mean across state variables and modes
            region_data = data[:, :, region_idx, :].mean()
            # Normalize to 0-1 range
            normalized = (region_data - data.min()) / (data.max() - data.min())
            activations[f"region_{region_idx}"] = float(normalized)

        return activations

    def _calculate_synchrony(self, data: np.ndarray) -> float:
        """Calculate global synchronization index"""
        # Use Kuramoto order parameter
        from scipy.signal import hilbert

        analytic_signal = hilbert(data.mean(axis=(1, 3)))
        phases = np.angle(analytic_signal)
        synchrony = np.abs(np.mean(np.exp(1j * phases)))

        return float(synchrony)

    def _calculate_dominant_frequency(self, data: np.ndarray) -> float:
        """Calculate dominant frequency from FFT"""
        from scipy.fft import fft, fftfreq

        signal = data.mean(axis=(1, 2, 3))
        fft_vals = np.abs(fft(signal))
        freqs = fftfreq(len(signal), d=0.001)  # Assuming 1ms sampling

        # Find peak frequency
        peak_idx = np.argmax(fft_vals[:len(fft_vals)//2])
        dominant_freq = abs(freqs[peak_idx])

        return float(dominant_freq)
```

---

## Deployment Updates

### Docker Compose Addition

```yaml
# docker-compose.brain-assistant.yml

services:
  backend:
    environment:
      - ENABLE_WEBSOCKETS=true
      - TVB_STREAMING_ENABLED=true
      - TVB_SERVICE_URL=http://tvb-service:8080
```

### Environment Variables

```bash
# .env
ENABLE_WEBSOCKETS=true
TVB_STREAMING_ENABLED=true
WEBSOCKET_HEARTBEAT_INTERVAL=30
MAX_SIMULATION_STREAM_RATE=20  # frames per second
```

---

## Success Metrics

1. **Latency**: < 100ms from simulation frame to frontend display
2. **Smoothness**: 20+ FPS animation of brain activity
3. **Synchronization**: AI message and simulation start within 2 seconds
4. **User Experience**: Users understand simulation results from 3D visualization

---

## Next Steps

1. Implement WebSocket infrastructure
2. Build 3D brain renderer with Three.js
3. Create streaming simulation agent
4. Test real-time performance
5. Add comparison overlays (real vs simulated EEG)
6. Implement playback controls and recording

**Status**: Ready for Implementation
**Priority**: High
**Estimated Timeline**: 4-6 weeks
