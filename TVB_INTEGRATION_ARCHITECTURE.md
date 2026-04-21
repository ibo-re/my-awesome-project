# TVB (The Virtual Brain) Integration Architecture

## Executive Summary

This document outlines the comprehensive integration strategy for incorporating The Virtual Brain (TVB) simulation platform with the neuron-analysis project. The integration will enable:

- **Patient-specific brain network simulations** using TVB's advanced neural dynamics models
- **3D visualization** of brain connectivity and simulation results
- **AI-powered diagnostic enhancement** by comparing real patient data (MRI/EEG) with TVB simulations
- **Virtual brain twins** for predictive modeling and treatment planning

---

## Table of Contents

1. [Integration Overview](#integration-overview)
2. [Architecture Design](#architecture-design)
3. [Component Breakdown](#component-breakdown)
4. [Implementation Phases](#implementation-phases)
5. [API Specifications](#api-specifications)
6. [Data Models](#data-models)
7. [Deployment Strategy](#deployment-strategy)
8. [Frontend Integration](#frontend-integration)

---

## Integration Overview

### Current System Capabilities

The neuron-analysis platform currently provides:
- Multi-agent AI system (Orchestrator, Imaging, EEG, Diagnostic, Simulation, Report)
- MRI processing with brain segmentation and volumetric analysis
- EEG analysis with spike detection and brain state classification
- Basic neural dynamics simulation (Jansen-Rit, Wilson-Cowan models)
- 3D visualization of brain structures

### TVB Capabilities to Integrate

TVB will add:
- **Advanced neural mass models**: Jansen-Rit, Wilson-Cowan, Generic 2D Oscillator, Kuramoto, etc.
- **Large-scale brain network simulations**: 68/84/998 region parcellations
- **Structural connectivity**: From MRI DTI data to connectivity matrices
- **Functional connectivity**: Simulated fMRI/EEG generation
- **Parameter exploration**: Virtual clinical trials with parameter sweeps
- **3D network visualization**: Interactive connectivity maps and time-series animations
- **REST API**: For programmatic access and external integration

### Value Proposition

1. **Enhanced Diagnostics**: Compare patient's real EEG/fMRI with simulated data to identify pathological patterns
2. **Predictive Modeling**: Test treatment effects virtually before clinical intervention
3. **Research Platform**: Enable neuroscience research with patient-specific models
4. **Educational Tool**: Visualize brain dynamics for medical education

---

## Architecture Design

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Frontend (Next.js)                           │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Brain Assistant (UNIFIED INTERFACE)                     │  │
│  │  ┌──────────────────┐  ┌──────────────────────────────┐ │  │
│  │  │   Chat Panel     │  │  3D Brain Visualization      │ │  │
│  │  │   (Left 40%)     │  │  (Right 60%)                 │ │  │
│  │  │                  │  │                              │ │  │
│  │  │  AI Responses    │  │  Real-Time TVB Simulation   │ │  │
│  │  │  + Diagnostics   │  │  (Three.js/WebGL)           │ │  │
│  │  │                  │  │  • Neural activity waves     │ │  │
│  │  │  ↕ WebSocket     │  │  • Region activations       │ │  │
│  │  │  Streaming       │  │  • Connectivity display     │ │  │
│  │  │                  │  │  ↕ WebSocket Streaming      │ │  │
│  │  └──────────────────┘  └──────────────────────────────┘ │  │
│  │           SIMULTANEOUS DISPLAY IN REAL-TIME             │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────┐  ┌──────────────┐                          │
│  │ TVB          │  │ Admin        │                          │
│  │ Dashboard    │  │ Tools        │                          │
│  └──────────────┘  └──────────────┘                          │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              │                               │
     HTTP REST API                    WebSocket API
    (FastAPI Router)                (Real-Time Streaming)
              │                               │
┌─────────────────────────────────────────────────────────────────┐
│                    Backend Services                             │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Multi-Agent System (Celery)                  │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐  │  │
│  │  │Orchestrator │  │   Imaging   │  │       EEG       │  │  │
│  │  │    Agent    │──│    Agent    │  │     Agent       │  │  │
│  │  └─────────────┘  └─────────────┘  └─────────────────┘  │  │
│  │         │               │                    │           │  │
│  │         └───────────────┴────────────────────┘           │  │
│  │                         │                                │  │
│  │                  ┌──────▼──────┐                        │  │
│  │                  │  TVB Agent  │ ← Streams frames via   │  │
│  │                  │(with Stream)│   WebSocket Manager    │  │
│  │                  └──────┬──────┘                        │  │
│  └─────────────────────────┼───────────────────────────────┘  │
│                            │                                   │
│  ┌────────────────────────▼────────────────────────────────┐  │
│  │         TVB Integration Layer                           │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │  │
│  │  │ TVB REST     │  │ TVB Docker   │  │ Connectivity │  │  │
│  │  │ Client       │  │ Service      │  │ Pipeline     │  │  │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │         WebSocket Connection Manager                     │  │
│  │  • Manages active connections per session               │  │
│  │  • Routes messages: AI text → Chat, Sim → 3D           │  │
│  │  • Handles streaming frames (20-30 FPS)                │  │
│  └─────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
         ┌────────────────────┼────────────────────┐
         │                    │                    │
    PostgreSQL            Redis Cache          S3 Storage
  (Simulations,         (Job Queue,         (NIfTI, HDF5,
   Connectivity,         State Mgmt,      Simulation Data)
   Parameters)          WS Sessions)
```

### Integration Strategy

We will implement a **hybrid integration approach**:

1. **Docker-based TVB Service**: Run TVB Framework as a containerized service
2. **REST API Integration**: Use TVB REST client for programmatic access
3. **Python Library Integration**: Use tvb-library directly for advanced computations
4. **Shared Storage**: Use S3 for large data files (connectivity matrices, simulation outputs)
5. **Database Synchronization**: Store TVB metadata in PostgreSQL alongside existing models

---

## Real-Time Brain Assistant Integration

### Overview

**KEY FEATURE**: TVB simulations are displayed **simultaneously** with AI diagnostic responses in a **unified Brain Assistant interface**. Users see:
- **Left Panel (40%)**: AI chat with streaming text responses
- **Right Panel (60%)**: Real-time 3D brain simulation visualization

### User Experience Flow

```
User: "Analyze this patient's epilepsy risk"
    ↓
┌────────────────────────────────────────────────────────┐
│  🤖 AI: "Analyzing MRI segmentation..."                │  [3D brain loads]
│  🤖 AI: "Detected hippocampal atrophy..."              │  [Regions highlight]
│  🧠 "Starting brain simulation..."                     │  [Network appears]
│  🤖 AI: "Running Jansen-Rit epilepsy model..."         │  [Activity waves start]
│  🤖 AI: "Simulation shows elevated excitability..."    │  [Pulsing regions]
│  📊 "Epilepsy Risk: 78% - High"                       │  [Final visualization]
└────────────────────────────────────────────────────────┘
     SIMULTANEOUS - Everything happens in real-time
```

### WebSocket Communication Protocol

#### Message Types

```typescript
// Streaming message types for real-time updates
type WebSocketMessage =
  | { type: "ai_message"; content: string; isStreaming: boolean }
  | { type: "simulation_start"; simulationId: string; connectivity: {...} }
  | { type: "simulation_frame"; timePoint: number; regionActivations: {...} }
  | { type: "simulation_progress"; progress: number; currentTime: number }
  | { type: "simulation_complete"; results: {...} };
```

#### Data Flow

```
Frontend WebSocket Client
    │
    ├─→ Sends: User message
    │
    ↓ Receives multiple message types:
    │
    ├─→ "ai_message" → Updates chat panel
    ├─→ "simulation_start" → Initializes 3D viewer
    ├─→ "simulation_frame" → Animates brain regions (20-30 FPS)
    ├─→ "simulation_progress" → Updates progress bar
    └─→ "simulation_complete" → Shows final results
```

### Backend Architecture for Real-Time Streaming

#### WebSocket Endpoint

**Location**: `/backend/app/api/v1/brain_assistant_ws.py`

```python
@router.websocket("/ws/brain-assistant/{session_id}")
async def brain_assistant_websocket(websocket: WebSocket, session_id: str):
    """
    Unified WebSocket endpoint for Brain Assistant
    Streams both AI responses and TVB simulation frames
    """
    await manager.connect(websocket, session_id)

    try:
        while True:
            # Receive user message
            data = await websocket.receive_json()

            # Process with AI + TVB in parallel
            await process_with_streaming(session_id, data, manager)

    except WebSocketDisconnect:
        manager.disconnect(session_id)
```

#### Streaming Processing Pipeline

```python
async def process_with_streaming(session_id, message, ws_manager):
    """
    1. Stream AI diagnostic response
    2. Determine if simulation needed
    3. If yes, stream simulation frames simultaneously
    4. Stream final AI analysis
    """

    # Step 1: AI responds (streaming)
    async for ai_chunk in diagnostic_agent.stream_response(message):
        await ws_manager.send_message(session_id, {
            "type": "ai_message",
            "content": ai_chunk,
            "isStreaming": True
        })

    # Step 2: Check if simulation needed
    if await should_simulate(message):
        # Step 3: Start simulation
        sim_id = await tvb_agent.create_simulation(...)

        await ws_manager.send_message(session_id, {
            "type": "simulation_start",
            "simulationId": sim_id,
            "connectivity": connectivity_viz_data
        })

        # Step 4: Stream simulation frames (real-time)
        async for frame in tvb_agent.stream_simulation(sim_id):
            await ws_manager.send_message(session_id, {
                "type": "simulation_frame",
                "timePoint": frame["time"],
                "regionActivations": frame["activations"],
                "globalMetrics": frame["metrics"]
            })
            # ~20-30 FPS streaming

        # Step 5: AI analyzes results
        analysis = await diagnostic_agent.analyze_simulation(sim_id)
        await ws_manager.send_message(session_id, {
            "type": "ai_message",
            "content": analysis
        })
```

### Frontend Implementation

#### Main Page Structure

**Location**: `/frontend/src/app/(dashboard)/brain-assistant/page.tsx`

```typescript
export default function BrainAssistantPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [activeSimulation, setActiveSimulation] = useState<SimulationState | null>(null);

  const { sendMessage, isConnected } = useBrainAssistantWebSocket({
    onAiMessage: (msg) => {
      // Update chat panel
      setMessages(prev => [...prev, msg]);
    },
    onSimulationFrame: (frame) => {
      // Update 3D visualization
      setActiveSimulation(prev => ({
        ...prev,
        frames: [...prev.frames, frame]
      }));
    }
  });

  return (
    <div className="h-screen flex">
      {/* Left: Chat Panel (40%) */}
      <ChatPanel messages={messages} onSend={sendMessage} />

      {/* Right: 3D Visualization (60%) */}
      <BrainVisualizationPanel simulation={activeSimulation} />
    </div>
  );
}
```

#### Real-Time 3D Component

**Location**: `/frontend/src/components/tvb/RealTimeBrainSimulation.tsx`

```typescript
export function RealTimeBrainSimulation({ frames }) {
  const [currentFrame, setCurrentFrame] = useState(0);

  useEffect(() => {
    if (frames.length > 0) {
      // Auto-advance to latest frame (real-time)
      setCurrentFrame(frames.length - 1);
    }
  }, [frames.length]);

  return (
    <Canvas>
      {/* Render brain regions with activation levels */}
      {connectivity.regions.map(region => (
        <BrainRegion
          key={region.id}
          position={region.position}
          activation={frames[currentFrame]?.activations[region.id]}
        />
      ))}

      {/* Render connections with flowing activity */}
      {connectivity.connections.map(conn => (
        <BrainConnection
          sourceActivation={frames[currentFrame]?.activations[conn.source]}
          targetActivation={frames[currentFrame]?.activations[conn.target]}
        />
      ))}
    </Canvas>
  );
}
```

### Key Features

1. **Zero Delay**: Simulation frames stream as they're computed (20-30 FPS)
2. **Synchronized**: AI messages and 3D visualization update simultaneously
3. **Interactive**: Users can rotate/zoom 3D brain while simulation runs
4. **Informative**: Live metrics display (synchrony, dominant frequency, mean activity)
5. **Responsive**: Smooth animations using React-Three-Fiber + Three.js

### Performance Considerations

- **Frame Rate**: Target 20-30 FPS for smooth visualization
- **WebSocket Bandwidth**: ~50KB per frame (compressed JSON)
- **Latency**: < 100ms from computation to display
- **Buffer Size**: Keep last 100 frames in memory for playback

### Deployment Requirements

```yaml
# docker-compose.yml additions
services:
  backend:
    environment:
      - ENABLE_WEBSOCKETS=true
      - TVB_STREAMING_ENABLED=true
      - MAX_SIMULATION_STREAM_RATE=30  # FPS
      - WEBSOCKET_HEARTBEAT_INTERVAL=30  # seconds
```

---

## Component Breakdown

### 1. TVB Simulation Agent

**Location**: `/agents/tvb_simulation/`

**Purpose**: Orchestrate TVB simulations, manage connectivity extraction, and coordinate with other agents

**Key Responsibilities**:
- Extract structural connectivity from MRI DTI data
- Convert imaging segmentation to TVB-compatible parcellations
- Configure and run TVB simulations with patient-specific parameters
- Generate synthetic EEG/fMRI from simulations
- Compare simulated vs. real patient data
- Perform parameter exploration and sensitivity analysis

**Dependencies**:
- TVB REST client (`tvb-rest-client`)
- TVB library (`tvb-library`) for direct Python access
- Imaging Agent (for connectivity extraction)
- EEG Agent (for comparison with real data)

### 2. TVB Service Container

**Location**: `/docker/tvb-service/`

**Purpose**: Run TVB Framework as a containerized microservice

**Configuration**:
```yaml
# docker-compose.tvb.yml
services:
  tvb-service:
    image: thevirtualbrain/tvb-run:latest
    container_name: tvb-service
    ports:
      - "8080:8080"
    volumes:
      - ./tvb-data:/root/TVB
      - ./tvb-storage:/opt/tvb-storage
    environment:
      - TVB_USER_HOME=/root/TVB
      - TVB_STORAGE=/opt/tvb-storage
      - KEYCLOAK_CONFIG=false
    networks:
      - neuron-analysis-network
    restart: unless-stopped
```

### 3. Connectivity Extraction Pipeline

**Location**: `/preprocessing/connectivity/`

**Purpose**: Extract structural and functional connectivity from neuroimaging data

**Components**:

#### a) Structural Connectivity (from DTI)
- Tractography processing
- Connectivity matrix generation
- Tract length calculation
- Weight normalization

#### b) Functional Connectivity (from fMRI)
- BOLD signal extraction per region
- Correlation matrix computation
- Graph theory metrics

#### c) Parcellation Mapping
- Map MRI segmentation to TVB parcellations:
  - Desikan-Killiany (68 regions)
  - Destrieux (148 regions)
  - AAL (90 regions)
  - Custom parcellations

### 4. Database Models

**Location**: `/database/models/tvb_models.py`

New SQLAlchemy models for TVB data:

```python
# TVB Connectivity Model
class TvbConnectivity(Base):
    connectivity_id: UUID (PK)
    mri_scan_id: UUID (FK to MriScan)
    parcellation_scheme: str (desikan-killiany-68, aal-90, etc.)
    connectivity_matrix: JSON  # Weights between regions
    tract_lengths: JSON  # Physical distances
    region_labels: JSON  # List of region names
    region_centers: JSON  # 3D coordinates
    created_at: datetime
    quality_score: float

# TVB Simulation Model
class TvbSimulation(Base):
    simulation_id: UUID (PK)
    study_id: UUID (FK to Study)
    connectivity_id: UUID (FK to TvbConnectivity)
    model_type: str (jansen-rit, wilson-cowan, generic-2d, etc.)
    model_parameters: JSON
    simulation_length: float (ms)
    integration_step: float (dt)
    monitors: JSON (EEG, fMRI, MEG configs)
    status: str (pending/running/completed/failed)
    started_at: datetime
    completed_at: datetime
    simulation_time: float (seconds)

# TVB Simulation Results
class TvbSimulationResult(Base):
    result_id: UUID (PK)
    simulation_id: UUID (FK)
    monitor_type: str (EEG, fMRI, BOLD, etc.)
    time_series_path: str (S3 path to HDF5 file)
    time_points: int
    sampling_rate: float
    data_shape: JSON
    summary_statistics: JSON

# TVB Parameter Exploration
class TvbParameterSweep(Base):
    sweep_id: UUID (PK)
    connectivity_id: UUID (FK)
    parameter_space: JSON  # Which params to vary
    sweep_config: JSON  # Grid/random/bayesian
    total_simulations: int
    completed_simulations: int
    status: str
    results_summary: JSON
```

### 5. API Endpoints

**Location**: `/backend/app/api/v1/tvb/`

#### Connectivity Endpoints
```
POST   /api/v1/tvb/connectivity/extract/{mri_scan_id}
       - Extract connectivity from MRI/DTI scan
       - Body: { parcellation: "desikan-killiany-68", method: "deterministic" }
       - Returns: { connectivity_id, job_id }

GET    /api/v1/tvb/connectivity/{connectivity_id}
       - Retrieve connectivity matrix and metadata

GET    /api/v1/tvb/connectivity/{connectivity_id}/visualize
       - Get 3D visualization data (nodes, edges, weights)

PUT    /api/v1/tvb/connectivity/{connectivity_id}/edit
       - Manually edit connectivity weights
       - Body: { region_i, region_j, new_weight }
```

#### Simulation Endpoints
```
POST   /api/v1/tvb/simulation/create
       - Create and configure new simulation
       - Body: {
           connectivity_id: UUID,
           model: "jansen-rit",
           parameters: { A: 3.25, B: 22, ... },
           length: 10000,  # ms
           monitors: ["EEG", "BOLD"]
         }
       - Returns: { simulation_id, job_id }

GET    /api/v1/tvb/simulation/{simulation_id}/status
       - Check simulation progress

GET    /api/v1/tvb/simulation/{simulation_id}/results
       - Download simulation results
       - Query params: monitor=EEG, format=json|hdf5

GET    /api/v1/tvb/simulation/{simulation_id}/visualize
       - Get visualization-ready time series data

POST   /api/v1/tvb/simulation/{simulation_id}/compare
       - Compare simulated vs. real patient data
       - Body: { eeg_recording_id: UUID }
       - Returns: { correlation, rmse, spectral_similarity }
```

#### Parameter Exploration Endpoints
```
POST   /api/v1/tvb/parameter-sweep/create
       - Create parameter exploration study
       - Body: {
           connectivity_id: UUID,
           model: "jansen-rit",
           parameter_ranges: {
             "A": [3.0, 3.5, 4.0],
             "B": [20, 22, 24]
           },
           method: "grid" | "random" | "bayesian"
         }

GET    /api/v1/tvb/parameter-sweep/{sweep_id}/progress
       - Check sweep progress

GET    /api/v1/tvb/parameter-sweep/{sweep_id}/results
       - Get parameter exploration results
       - Returns best parameters and sensitivity analysis
```

#### Model Library Endpoints
```
GET    /api/v1/tvb/models/list
       - List available TVB neural mass models
       - Returns: [{ name, parameters, description }, ...]

GET    /api/v1/tvb/models/{model_name}/parameters
       - Get parameter schema for specific model

GET    /api/v1/tvb/parcellations/list
       - List available brain parcellations
```

### 6. TVB Integration Service

**Location**: `/backend/app/services/tvb_service.py`

Core service class that wraps TVB functionality:

```python
class TVBIntegrationService:
    """Service for integrating with The Virtual Brain"""

    def __init__(self):
        self.tvb_client = TVBClient("http://tvb-service:8080")
        self.db = DatabaseService()
        self.s3 = S3Service()

    async def extract_connectivity(
        self,
        mri_scan_id: UUID,
        parcellation: str = "desikan-killiany-68"
    ) -> TvbConnectivity:
        """Extract connectivity matrix from MRI scan"""

    async def create_simulation(
        self,
        connectivity_id: UUID,
        model_config: SimulationConfig
    ) -> TvbSimulation:
        """Create and queue TVB simulation"""

    async def run_simulation(
        self,
        simulation_id: UUID
    ) -> TvbSimulationResult:
        """Execute TVB simulation (Celery task)"""

    async def compare_with_real_data(
        self,
        simulation_id: UUID,
        eeg_recording_id: UUID
    ) -> ComparisonResult:
        """Compare simulated EEG with patient's real EEG"""

    async def parameter_exploration(
        self,
        sweep_config: ParameterSweepConfig
    ) -> ParameterSweepResults:
        """Run parameter exploration study"""
```

### 7. Frontend Components

#### A) Brain Assistant (Primary Interface)

**Location**: `/frontend/src/app/(dashboard)/brain-assistant/`

**Purpose**: Unified interface where users interact with AI and see simulations simultaneously

```
/brain-assistant/
├── page.tsx                           # Main split-view page
├── components/
│   ├── BrainAssistantLayout.tsx      # Split layout manager
│   ├── ChatPanel.tsx                 # Left: AI chat interface
│   ├── BrainVisualizationPanel.tsx   # Right: 3D simulation
│   └── SimulationControls.tsx        # Playback controls
└── hooks/
    ├── useBrainAssistantWebSocket.ts # WebSocket connection
    ├── useSimulationStream.ts        # Simulation streaming
    └── use3DBrainAnimation.ts        # Animation control
```

#### B) TVB Management Dashboard (Admin)

**Location**: `/frontend/src/app/(dashboard)/tvb/`

**Purpose**: Separate interface for managing simulations, connectivity, and parameter exploration

```
/tvb/
├── page.tsx                    # TVB Dashboard
├── connectivity/
│   ├── page.tsx               # Connectivity overview
│   ├── [id]/
│   │   ├── page.tsx          # Connectivity detail & editor
│   │   └── visualize/
│   │       └── page.tsx      # 3D connectivity visualization
├── simulation/
│   ├── page.tsx               # Simulations list
│   ├── create/
│   │   └── page.tsx          # Simulation configurator
│   ├── [id]/
│   │   ├── page.tsx          # Simulation detail
│   │   └── results/
│   │       └── page.tsx      # Results viewer & comparison
└── parameter-sweep/
    ├── page.tsx               # Parameter exploration dashboard
    └── [id]/
        └── page.tsx          # Sweep results & analysis
```

#### Key Components

**1. BrainConnectivityViewer Component**
```typescript
// Location: /frontend/src/components/tvb/BrainConnectivityViewer.tsx

interface Props {
  connectivityId: string;
  interactive?: boolean;
  showWeights?: boolean;
}

export function BrainConnectivityViewer({
  connectivityId,
  interactive = true,
  showWeights = true
}: Props) {
  // Uses Three.js/React-Three-Fiber for 3D rendering
  // Features:
  // - 3D brain regions as spheres/meshes
  // - Edges colored by weight strength
  // - Interactive rotation, zoom, pan
  // - Region selection and highlighting
  // - Edge filtering by weight threshold
  // - Animation of signal propagation
}
```

**2. SimulationConfigurator Component**
```typescript
// Location: /frontend/src/components/tvb/SimulationConfigurator.tsx

export function SimulationConfigurator() {
  // Features:
  // - Select connectivity matrix
  // - Choose neural mass model
  // - Configure model parameters with validation
  // - Set simulation length and integration step
  // - Select monitors (EEG, fMRI, BOLD)
  // - Preset configurations for common scenarios
  // - Parameter tooltips with neuroscience explanations
}
```

**3. SimulationResultsViewer Component**
```typescript
// Location: /frontend/src/components/tvb/SimulationResultsViewer.tsx

export function SimulationResultsViewer({ simulationId }: Props) {
  // Features:
  // - Time series plots (interactive with Plotly)
  // - 3D brain activation animation
  // - Spectral analysis (FFT, power spectrum)
  // - Connectivity matrix heatmap
  // - Compare with real patient data (overlay plots)
  // - Export results (CSV, HDF5, images)
}
```

**4. ParameterSpaceExplorer Component**
```typescript
// Location: /frontend/src/components/tvb/ParameterSpaceExplorer.tsx

export function ParameterSpaceExplorer({ sweepId }: Props) {
  // Features:
  // - Heatmap of parameter space
  // - Sensitivity analysis charts
  // - Best parameter identification
  // - Interactive parameter sliders
  // - Compare multiple simulations
}
```

---

## Implementation Phases

### Phase 1: Foundation + Real-Time Infrastructure (Weeks 1-3)

**Objectives**: Set up TVB integration and real-time streaming infrastructure

**Tasks**:
1. ✅ Set up TVB Docker container
2. ✅ Install tvb-rest-client and tvb-library
3. ✅ Create database models for TVB data
4. ✅ Implement TVBIntegrationService base class
5. ✅ Create basic connectivity extraction pipeline
6. ✅ Set up API endpoints structure
7. ✅ **NEW**: Implement WebSocket infrastructure
8. ✅ **NEW**: Create WebSocket connection manager
9. ✅ **NEW**: Build Brain Assistant split-view layout

**Deliverables**:
- TVB service running in Docker
- Database migrations for new models
- Basic TVB service wrapper
- API skeleton with health check
- **WebSocket endpoint for real-time streaming**
- **Brain Assistant UI layout (chat + 3D viewer)**

### Phase 2: Connectivity Pipeline (Weeks 3-4)

**Objectives**: Extract and visualize brain connectivity

**Tasks**:
1. ✅ Implement structural connectivity extraction from DTI
2. ✅ Implement parcellation mapping (Desikan-Killiany)
3. ✅ Create connectivity storage in database
4. ✅ Build 3D connectivity visualization frontend
5. ✅ Implement connectivity editor
6. ✅ Add connectivity quality metrics

**Deliverables**:
- Working connectivity extraction pipeline
- 3D visualization of connectivity matrices
- Interactive connectivity editor
- Quality assessment reports

### Phase 3: Real-Time Simulation Streaming (Weeks 5-8)

**Objectives**: Run TVB simulations with real-time streaming to Brain Assistant

**Tasks**:
1. ✅ Implement simulation configuration API
2. ✅ Integrate TVB neural mass models (Jansen-Rit, Wilson-Cowan)
3. ✅ **Create streaming simulation agent** (yields frames as computed)
4. ✅ Build simulation results storage
5. ✅ Implement EEG/fMRI monitor outputs
6. ✅ **WebSocket streaming integration** (20-30 FPS to frontend)
7. ✅ **Real-time 3D brain visualization** with Three.js
8. ✅ **Synchronized AI + simulation display** in Brain Assistant
9. ✅ Add time series visualization
10. ✅ Implement playback controls (pause, speed adjustment)

**Deliverables**:
- Functional streaming simulation pipeline
- Multiple neural mass models supported
- **Real-time 20-30 FPS visualization in Brain Assistant**
- **Simultaneous AI chat + 3D brain display**
- Interactive results visualization with playback controls

### Phase 4: Diagnostic Integration (Weeks 8-9)

**Objectives**: Compare simulations with real patient data

**Tasks**:
1. ✅ Implement simulation-vs-real comparison algorithms
2. ✅ Create diagnostic insights from comparisons
3. ✅ Integrate with existing DiagnosticAgent
4. ✅ Build comparison visualization UI
5. ✅ Add correlation and similarity metrics

**Deliverables**:
- Automated comparison workflows
- Diagnostic insights from simulation mismatches
- Comparison visualization dashboard

### Phase 5: Parameter Exploration (Weeks 10-11)

**Objectives**: Enable parameter space exploration and optimization

**Tasks**:
1. ✅ Implement parameter sweep infrastructure
2. ✅ Add grid search, random search, Bayesian optimization
3. ✅ Create distributed simulation execution
4. ✅ Build parameter space visualization
5. ✅ Implement sensitivity analysis

**Deliverables**:
- Parameter exploration framework
- Parallel simulation execution
- Interactive parameter space explorer
- Sensitivity analysis reports

### Phase 6: Advanced Features (Weeks 12-14)

**Objectives**: Add advanced TVB capabilities

**Tasks**:
1. ✅ Virtual treatment simulation
2. ✅ Multi-scale modeling (TVB + NEST)
3. ✅ Custom connectivity editing
4. ✅ Export to TVB native format
5. ✅ Integration with brain assistant AI
6. ✅ Automated report generation

**Deliverables**:
- Treatment simulation workflows
- Advanced modeling capabilities
- Seamless AI assistant integration
- Comprehensive reports with simulations

---

## Deployment Strategy

### Docker Compose Configuration

```yaml
# docker-compose.tvb-integration.yml

version: '3.8'

services:
  # Existing services (postgres, redis, backend, frontend...)

  tvb-service:
    image: thevirtualbrain/tvb-run:2.10
    container_name: tvb-service
    ports:
      - "8080:8080"
    volumes:
      - tvb-data:/root/TVB
      - tvb-storage:/opt/tvb-storage
      - ./tvb-config:/opt/tvb-config
    environment:
      - TVB_USER_HOME=/root/TVB
      - TVB_STORAGE=/opt/tvb-storage
      - KEYCLOAK_CONFIG=false
      - TVB_MAX_MEMORY=8G
    networks:
      - neuron-analysis-network
    restart: unless-stopped
    deploy:
      resources:
        limits:
          memory: 8G
          cpus: '4'

  celery-tvb-worker:
    build: ./backend
    command: celery -A app.celery_app worker -Q tvb-simulations -c 2
    environment:
      - TVB_SERVICE_URL=http://tvb-service:8080
    volumes:
      - ./backend:/app
      - tvb-storage:/opt/tvb-storage
    depends_on:
      - redis
      - postgres
      - tvb-service
    networks:
      - neuron-analysis-network

volumes:
  tvb-data:
  tvb-storage:

networks:
  neuron-analysis-network:
    driver: bridge
```

### Environment Variables

```bash
# .env additions

# TVB Configuration
TVB_SERVICE_URL=http://tvb-service:8080
TVB_REST_API_VERSION=v1
TVB_MAX_MEMORY=8G
TVB_STORAGE_PATH=/opt/tvb-storage

# Simulation defaults
TVB_DEFAULT_SIMULATION_LENGTH=10000  # ms
TVB_DEFAULT_INTEGRATION_STEP=0.1  # ms
TVB_DEFAULT_PARCELLATION=desikan-killiany-68

# Resource limits
TVB_MAX_CONCURRENT_SIMULATIONS=5
TVB_SIMULATION_TIMEOUT=3600  # seconds
```

---

## Data Flow Examples

### Example 1: Patient-Specific Simulation Workflow

```
1. Upload patient MRI (T1 + DTI)
   ↓
2. ImagingAgent processes MRI
   - Brain segmentation
   - Region identification
   ↓
3. TVBSimulationAgent extracts connectivity
   - DTI tractography
   - Generate connectivity matrix
   - Map to Desikan-Killiany parcellation
   ↓
4. Configure simulation
   - Select model: Jansen-Rit (epilepsy)
   - Set parameters based on patient profile
   - Add EEG monitor
   ↓
5. Run simulation (Celery task)
   - TVB simulates 10 seconds of activity
   - Generate synthetic EEG
   ↓
6. Compare with patient's real EEG
   - Correlation analysis
   - Spectral similarity
   - Spike pattern matching
   ↓
7. Generate diagnostic insights
   - Identify regions with abnormal dynamics
   - Suggest parameter adjustments (treatment)
   - Predict seizure propensity
   ↓
8. Visualize results in Brain Assistant
   - 3D brain with highlighted regions
   - Time series comparison plots
   - Treatment recommendations
```

### Example 2: Virtual Treatment Planning

```
1. Start with patient's connectivity + diagnosed condition
   ↓
2. Run baseline simulation (current state)
   ↓
3. Create treatment scenarios:
   - Scenario A: Reduce excitability in region X
   - Scenario B: Increase inhibition globally
   - Scenario C: Modify specific connections
   ↓
4. Run parameter sweep with treatment parameters
   ↓
5. Compare outcomes:
   - Seizure frequency prediction
   - Side effects estimation
   - Optimal parameter identification
   ↓
6. Recommend treatment:
   - Drug dosage estimation
   - Stimulation parameters
   - Surgical target identification
```

---

## Technology Stack Summary

### Backend
- **TVB Framework**: Docker container (thevirtualbrain/tvb-run)
- **TVB Python Libraries**: tvb-library, tvb-rest-client
- **Integration**: FastAPI, Celery, PostgreSQL, Redis
- **Scientific Computing**: NumPy, SciPy, Nibabel, Nilearn

### Frontend
- **3D Visualization**: Three.js, React-Three-Fiber
- **Plotting**: Plotly.js, D3.js
- **UI Framework**: Next.js, React, TypeScript
- **State Management**: React Query, Zustand

### Storage
- **Database**: PostgreSQL (metadata, connectivity, parameters)
- **Object Storage**: S3 (HDF5 files, NIfTI, simulation outputs)
- **Cache**: Redis (job status, simulation state)

### Deployment
- **Containerization**: Docker, Docker Compose
- **Orchestration**: Kubernetes (production)
- **Monitoring**: Prometheus, Grafana

---

## Security Considerations

1. **Authentication**: Extend existing JWT auth to TVB endpoints
2. **Authorization**: RBAC for simulation access (researcher, clinician roles)
3. **Data Privacy**: HIPAA compliance for patient simulations
4. **Resource Limits**: Prevent resource exhaustion from large simulations
5. **Audit Logging**: Track all simulation runs and parameter changes

---

## Performance Optimization

1. **Caching**: Redis cache for connectivity matrices and common simulations
2. **Lazy Loading**: Stream large time series data instead of loading all at once
3. **Downsampling**: Reduce visualization data resolution for responsiveness
4. **Parallel Processing**: Use Celery for concurrent simulations
5. **Database Indexing**: Index on connectivity_id, simulation_id, study_id

---

## Testing Strategy

1. **Unit Tests**: Test each TVB service method
2. **Integration Tests**: Test full simulation workflows
3. **Performance Tests**: Benchmark simulation execution time
4. **Validation Tests**: Compare with TVB ground truth results
5. **UI Tests**: Test 3D visualization components

---

## Future Enhancements

1. **Multi-scale Modeling**: Integrate TVB with NEST for spiking networks
2. **Real-time Simulation**: Stream simulation data as it's generated
3. **Collaborative Features**: Share simulations between researchers
4. **Machine Learning**: Train models to predict optimal parameters
5. **Cloud HPC**: Offload large simulations to cloud compute
6. **Mobile App**: View simulations on mobile devices
7. **VR/AR**: Immersive 3D brain visualization

---

## Success Metrics

1. **Simulation Accuracy**: Correlation > 0.7 with real patient data
2. **Performance**: Complete 10s simulation in < 5 minutes
3. **User Adoption**: 50+ simulations run in first month
4. **Diagnostic Value**: 20% improvement in diagnostic confidence
5. **Research Output**: 3+ publications using the platform

---

## References

1. [The Virtual Brain GitHub](https://github.com/the-virtual-brain/tvb-root)
2. [TVB Documentation](https://docs.thevirtualbrain.org)
3. [TVB REST API](https://docs.thevirtualbrain.org/api/tvb.interfaces.rest.client.html)
4. [TVB on EBRAINS](https://www.ebrains.eu/tools/the-virtual-brain)
5. [Neural Mass Models Review](https://www.frontiersin.org/articles/10.3389/fninf.2013.00010)

---

## Appendix: TVB Model Parameters

### Jansen-Rit Model (Epilepsy)
```python
{
  "A": 3.25,      # mV, Excitatory PSP amplitude
  "B": 22.0,      # mV, Inhibitory PSP amplitude
  "a": 100.0,     # 1/s, Excitatory rate constant
  "b": 50.0,      # 1/s, Inhibitory rate constant
  "v0": 6.0,      # mV, Firing threshold
  "nu_max": 0.0025, # 1/s, Maximum firing rate
  "r": 0.56,      # 1/mV, Sigmoid slope
  "C": 135.0,     # Connectivity constant
  "C1": 1.0 * C,
  "C2": 0.8 * C,
  "C3": 0.25 * C,
  "C4": 0.25 * C
}
```

### Wilson-Cowan Model (Excitatory-Inhibitory Balance)
```python
{
  "c_ee": 12.0,   # E-E coupling
  "c_ei": 4.0,    # E-I coupling
  "c_ie": 13.0,   # I-E coupling
  "c_ii": 11.0,   # I-I coupling
  "tau_e": 10.0,  # ms, E time constant
  "tau_i": 10.0,  # ms, I time constant
  "a_e": 1.2,     # E gain
  "a_i": 1.0,     # I gain
  "b_e": 2.8,     # E threshold
  "b_i": 4.0,     # I threshold
  "theta_e": 0.0, # E external input
  "theta_i": 0.0  # I external input
}
```

---

**Document Version**: 1.0
**Last Updated**: 2025-01-12
**Author**: AI Architecture Team
**Status**: Ready for Implementation
