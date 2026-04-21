"""
WebSocket endpoint for Brain Assistant
Handles real-time streaming of AI responses and TVB simulations
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends, HTTPException, Query, status
from typing import Dict, List, Optional, Any
import asyncio
import json
import logging
import uuid
from datetime import datetime
from sqlalchemy.orm import Session
from database.connection import get_db
from database.models import Study, User
from database.models.tvb_models import TvbSimulation, TvbConnectivity
from app.api.dependencies import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter()


class BrainAssistantConnectionManager:
    """
    Manages WebSocket connections for Brain Assistant sessions
    """

    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.session_metadata: Dict[str, Dict] = {}

    async def connect(self, websocket: WebSocket, session_id: str, user_id: Optional[str] = None):
        """
        Accept a new WebSocket connection
        """
        await websocket.accept()
        self.active_connections[session_id] = websocket
        self.session_metadata[session_id] = {
            "user_id": user_id,
            "connected_at": datetime.utcnow(),
            "message_count": 0,
            "active_simulation": None
        }
        logger.info(f"WebSocket connected: session_id={session_id}, user_id={user_id}")

    def disconnect(self, session_id: str):
        """
        Remove a WebSocket connection
        """
        if session_id in self.active_connections:
            self.active_connections.pop(session_id)
            metadata = self.session_metadata.pop(session_id, {})
            logger.info(f"WebSocket disconnected: session_id={session_id}, messages={metadata.get('message_count', 0)}")

    async def send_message(self, session_id: str, message: dict):
        """
        Send a message to a specific WebSocket connection
        """
        websocket = self.active_connections.get(session_id)
        if websocket:
            try:
                await websocket.send_json(message)
                if session_id in self.session_metadata:
                    self.session_metadata[session_id]["message_count"] += 1
                return True
            except Exception as e:
                logger.error(f"Error sending message to {session_id}: {str(e)}")
                return False
        return False

    async def broadcast(self, message: dict, exclude_session: Optional[str] = None):
        """
        Broadcast a message to all connected clients
        """
        disconnected = []
        for session_id, websocket in self.active_connections.items():
            if session_id != exclude_session:
                try:
                    await websocket.send_json(message)
                except Exception as e:
                    logger.error(f"Error broadcasting to {session_id}: {str(e)}")
                    disconnected.append(session_id)

        # Clean up disconnected sessions
        for session_id in disconnected:
            self.disconnect(session_id)

    def get_active_sessions(self) -> List[Dict]:
        """
        Get information about all active sessions
        """
        return [
            {
                "session_id": session_id,
                **metadata
            }
            for session_id, metadata in self.session_metadata.items()
        ]


# Global connection manager instance
manager = BrainAssistantConnectionManager()


@router.websocket("/ws/brain-assistant/{session_id}")
async def brain_assistant_websocket(
    websocket: WebSocket,
    session_id: str,
    token: Optional[str] = Query(None),  # Token can be passed as query parameter
    db: Session = Depends(get_db)
):
    """
    Main WebSocket endpoint for Brain Assistant
    Handles both AI chat and TVB simulation streaming
    Requires authentication via token (query param or Authorization header)
    """
    # Try to get token from query parameter or Authorization header
    if not token:
        # Try to extract from Authorization header
        auth_header = websocket.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header.replace("Bearer ", "")

    # Validate token and get user
    if not token:
        logger.warning(f"WebSocket connection attempt without token: session_id={session_id}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication required")
        return

    # Reuse the existing authentication logic from get_current_user dependency
    # We just need to manually call it since WebSockets can't use Depends() the same way
    try:
        # Use the same authentication logic as get_current_user in dependencies.py
        from app.api.dependencies import get_current_user
        from fastapi.security import OAuth2PasswordBearer

        # Create a mock oauth2_scheme with the token to reuse get_current_user logic
        class TokenHolder:
            def __init__(self, token):
                self.token = token
            def __call__(self):
                return self.token

        # Get the authenticated user using the existing logic
        try:
            # Directly call the get_current_user function with our token
            user = get_current_user(token=token, db=db)
        except HTTPException as e:
            logger.warning(f"Token validation failed for WebSocket: session_id={session_id}, error={e.detail}")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=e.detail)
            return
        except Exception as e:
            logger.error(f"Authentication error for WebSocket: {str(e)}")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication failed")
            return

        # Authentication successful - connect WebSocket
        await manager.connect(websocket, session_id, str(user.id))
        logger.info(f"Authenticated WebSocket connection: user={user.email}, session_id={session_id}")

    except Exception as e:
        logger.error(f"Unexpected authentication error for WebSocket: {str(e)}")
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication failed")
        return

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_json()

            # Process the message
            await process_brain_assistant_message(
                session_id=session_id,
                data=data,
                websocket_manager=manager,
                db=db
            )

    except WebSocketDisconnect:
        manager.disconnect(session_id)
        logger.info(f"Client disconnected: {session_id}")
    except Exception as e:
        logger.error(f"WebSocket error for {session_id}: {str(e)}")
        manager.disconnect(session_id)
        await websocket.close()


async def process_brain_assistant_message(
    session_id: str,
    data: dict,
    websocket_manager: BrainAssistantConnectionManager,
    db: Session
):
    """
    Process incoming messages from Brain Assistant client
    """
    message_type = data.get("type", "message")
    content = data.get("message", "")
    study_id = data.get("study_id")

    logger.info(f"Processing message: session_id={session_id}, type={message_type}")

    if message_type == "message":
        # User sent a chat message
        await handle_chat_message(
            session_id=session_id,
            content=content,
            study_id=study_id,
            websocket_manager=websocket_manager,
            db=db
        )

    elif message_type == "start_simulation":
        # Start a TVB simulation
        await handle_start_simulation(
            session_id=session_id,
            config=data.get("config", {}),
            study_id=study_id,
            websocket_manager=websocket_manager,
            db=db
        )

    elif message_type == "stop_simulation":
        # Stop running simulation
        await handle_stop_simulation(
            session_id=session_id,
            simulation_id=data.get("simulation_id"),
            websocket_manager=websocket_manager,
            db=db
        )

    elif message_type == "control":
        # Playback control (pause, resume, speed)
        await handle_playback_control(
            session_id=session_id,
            control=data.get("control"),
            value=data.get("value"),
            websocket_manager=websocket_manager
        )

    elif message_type == "ping":
        # Health check
        await websocket_manager.send_message(session_id, {"type": "pong", "timestamp": datetime.utcnow().isoformat()})


async def handle_chat_message(
    session_id: str,
    content: str,
    study_id: Optional[str],
    websocket_manager: BrainAssistantConnectionManager,
    db: Session
):
    """
    Handle user chat messages with AI diagnostic agent using real-time streaming
    """
    # Stream AI response with real-time Ollama streaming (like Claude Code)
    await stream_ai_response(
        content=content,
        study_id=study_id,
        db=db,
        session_id=session_id,
        websocket_manager=websocket_manager
    )

    # Check if simulation is needed
    if should_run_simulation(content):
        await trigger_simulation(
            session_id=session_id,
            study_id=study_id,
            websocket_manager=websocket_manager,
            db=db
        )


async def handle_start_simulation(
    session_id: str,
    config: dict,
    study_id: Optional[str],
    websocket_manager: BrainAssistantConnectionManager,
    db: Session
):
    """
    Start a TVB simulation with streaming
    """
    # === TEMPORARY TEST CODE ===
    # Use mock agent for testing since TVBSimulationAgent doesn't exist yet
    use_test_mode = True

    if use_test_mode:
        # Create a dummy agent for testing
        class MockTVBAgent:
            async def stream_simulation(self, sim_id, config):
                # This won't be used since we override in stream_simulation_frames
                yield {}
        tvb_agent = MockTVBAgent()
    else:
        # Original code - import real TVB agent when available
        from agents.simulation.tvb_agent import TVBSimulationAgent
        tvb_agent = TVBSimulationAgent()
    # === END TEST CODE ===

    # Create simulation ID
    simulation_id = f"sim_{uuid.uuid4().hex[:8]}"

    # Get or create connectivity
    connectivity_data = await get_connectivity_data(study_id, db)

    # Send simulation start message
    await websocket_manager.send_message(session_id, {
        "type": "simulation_start",
        "simulationId": simulation_id,
        "connectivity": connectivity_data,
        "config": {
            "model": config.get("model", "jansen-rit"),
            "duration": config.get("duration", 10000),
            "samplingRate": config.get("samplingRate", 1000)
        },
        "timestamp": datetime.utcnow().isoformat()
    })

    # Update session metadata
    websocket_manager.session_metadata[session_id]["active_simulation"] = simulation_id

    # Start streaming simulation frames
    asyncio.create_task(
        stream_simulation_frames(
            session_id=session_id,
            simulation_id=simulation_id,
            config=config,
            connectivity_data=connectivity_data,
            websocket_manager=websocket_manager,
            tvb_agent=tvb_agent
        )
    )


async def stream_simulation_frames(
    session_id: str,
    simulation_id: str,
    config: dict,
    connectivity_data: dict,
    websocket_manager: BrainAssistantConnectionManager,
    tvb_agent
):
    """
    Stream simulation frames in real-time
    """
    try:
        frame_count = 0
        total_duration = config.get("duration", 10000)

        # === TEMPORARY TEST CODE - REMOVE AFTER TESTING ===
        # Using mock simulator for testing TVB streaming
        # Set use_test_simulator to False to use production TVB agent
        use_test_simulator = True  # Toggle this for testing

        if use_test_simulator:
            try:
                from app.test_utils.mock_tvb_simulator import run_mock_simulation
                frame_generator = run_mock_simulation(simulation_id, config)
            except ImportError:
                # Fallback to original implementation if test module not found
                frame_generator = tvb_agent.stream_simulation(simulation_id, config)
        else:
            # Original production code - keep this
            frame_generator = tvb_agent.stream_simulation(simulation_id, config)
        # === END TEST CODE ===

        # Stream frames (original code)
        async for frame in frame_generator:
            frame_count += 1

            # Send frame to client
            await websocket_manager.send_message(session_id, {
                "type": "simulation_frame",
                "simulationId": simulation_id,
                "timePoint": frame["time"],
                "regionActivations": frame["activations"],
                "globalMetrics": frame.get("metrics", {}),
                "frameNumber": frame_count,
                "timestamp": datetime.utcnow().isoformat()
            })

            # Send progress update
            progress = (frame["time"] / total_duration) * 100
            if frame_count % 10 == 0:  # Send progress every 10 frames
                await websocket_manager.send_message(session_id, {
                    "type": "simulation_progress",
                    "simulationId": simulation_id,
                    "progress": progress,
                    "currentTime": frame["time"],
                    "totalTime": total_duration,
                    "timestamp": datetime.utcnow().isoformat()
                })

        # Simulation complete
        await websocket_manager.send_message(session_id, {
            "type": "simulation_complete",
            "simulationId": simulation_id,
            "results": {
                "timeSeriesUrl": f"/api/v1/simulations/{simulation_id}/download",
                "totalFrames": frame_count,
                "diagnosticInsights": [
                    "Simulation completed successfully",
                    f"Processed {frame_count} frames",
                    "Results available for download"
                ]
            },
            "timestamp": datetime.utcnow().isoformat()
        })

    except Exception as e:
        logger.error(f"Error streaming simulation {simulation_id}: {str(e)}")
        await websocket_manager.send_message(session_id, {
            "type": "simulation_error",
            "simulationId": simulation_id,
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        })

    finally:
        # Clear active simulation
        if session_id in websocket_manager.session_metadata:
            websocket_manager.session_metadata[session_id]["active_simulation"] = None


async def handle_stop_simulation(
    session_id: str,
    simulation_id: str,
    websocket_manager: BrainAssistantConnectionManager,
    db: Session
):
    """
    Stop a running simulation
    """
    # TODO: Implement simulation cancellation
    await websocket_manager.send_message(session_id, {
        "type": "simulation_stopped",
        "simulationId": simulation_id,
        "timestamp": datetime.utcnow().isoformat()
    })


async def handle_playback_control(
    session_id: str,
    control: str,
    value: Any,
    websocket_manager: BrainAssistantConnectionManager
):
    """
    Handle simulation playback controls (pause, resume, speed)
    """
    # TODO: Implement playback control logic
    await websocket_manager.send_message(session_id, {
        "type": "control_acknowledged",
        "control": control,
        "value": value,
        "timestamp": datetime.utcnow().isoformat()
    })


# Helper functions
async def stream_ai_response(
    content: str,
    study_id: Optional[str],
    db: Session,
    session_id: str,
    websocket_manager: BrainAssistantConnectionManager
):
    """
    Stream AI response in real-time like Claude Code.
    Uses Ollama's native streaming for smooth character-by-character output.
    """
    from services.unified_diagnostic_service import get_unified_service
    from services.ollama_service import get_ollama_service
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    # Check if message contains a prediction request
    prediction_keywords = ["predict", "diagnose", "classify", "analyze", "assessment", "evaluate"]
    is_prediction_request = any(keyword in content.lower() for keyword in prediction_keywords)

    # Get unified diagnostic service
    unified_service = get_unified_service()
    model_status = unified_service.get_model_status()

    # Check if any model is loaded
    any_model_loaded = model_status['alzheimers']['loaded'] or model_status['epilepsy']['loaded']

    accumulated_text = ""

    if not any_model_loaded:
        response = "I understand you're asking about: " + content + ". "
        response += "However, the diagnostic models are not currently loaded. "
        response += "Please contact an administrator to load the models for AI-powered diagnostics."

        # Stream the response
        for char in response:
            accumulated_text += char
            await websocket_manager.send_message(session_id, {
                "type": "ai_message",
                "content": accumulated_text,
                "isStreaming": True,
                "timestamp": datetime.utcnow().isoformat()
            })
            await asyncio.sleep(0.01)  # Small delay for smooth streaming

        # Final message
        await websocket_manager.send_message(session_id, {
            "type": "ai_message",
            "content": accumulated_text,
            "isStreaming": False,
            "timestamp": datetime.utcnow().isoformat()
        })
        return

    # Check if we have study data available for prediction
    if is_prediction_request and study_id:
        try:
            # Send progress: Fetching study
            await websocket_manager.send_message(session_id, {
                "type": "prediction_progress",
                "stage": "fetching_study",
                "progress": 10,
                "message": "Fetching study data...",
                "timestamp": datetime.utcnow().isoformat()
            })

            # Fetch study information from database
            study = db.query(Study).filter(Study.id == study_id).first()

            if study:
                # Extract data
                await websocket_manager.send_message(session_id, {
                    "type": "prediction_progress",
                    "stage": "extracting_data",
                    "progress": 20,
                    "message": "Extracting clinical data...",
                    "timestamp": datetime.utcnow().isoformat()
                })

                clinical_text = extract_clinical_text_from_study(study)
                mri_path = extract_mri_path_from_study(study)
                eeg_path = extract_eeg_path_from_study(study)

                if clinical_text and (mri_path or eeg_path):
                    intent = classify_diagnostic_intent(study)

                    # Run prediction
                    await websocket_manager.send_message(session_id, {
                        "type": "prediction_progress",
                        "stage": "running_inference",
                        "progress": 40,
                        "message": f"Running {intent} diagnostic model...",
                        "timestamp": datetime.utcnow().isoformat()
                    })

                    loop = asyncio.get_event_loop()
                    with ThreadPoolExecutor() as executor:
                        prediction_result = await loop.run_in_executor(
                            executor,
                            lambda: unified_service.predict_auto(
                                clinical_text=clinical_text,
                                image_path=mri_path,
                                signal_path=eeg_path,
                                return_embeddings=False
                            )
                        )

                    # Processing results
                    await websocket_manager.send_message(session_id, {
                        "type": "prediction_progress",
                        "stage": "processing_results",
                        "progress": 80,
                        "message": "Processing results...",
                        "timestamp": datetime.utcnow().isoformat()
                    })

                    model_type = prediction_result.get('model_type', 'unknown')
                    predicted_class = prediction_result.get('diagnosis', prediction_result.get('predicted_class', 'UNKNOWN'))
                    confidence = prediction_result['confidence']
                    probabilities = prediction_result['probabilities']

                    # Complete
                    await websocket_manager.send_message(session_id, {
                        "type": "prediction_progress",
                        "stage": "complete",
                        "progress": 100,
                        "message": "Prediction complete!",
                        "timestamp": datetime.utcnow().isoformat()
                    })

                    # Generate AI-powered explanation with REAL-TIME STREAMING
                    ollama_service = get_ollama_service()

                    if ollama_service.is_available():
                        # Use Ollama streaming for real-time character-by-character output
                        await websocket_manager.send_message(session_id, {
                            "type": "prediction_progress",
                            "stage": "generating_explanation",
                            "progress": 90,
                            "message": "Generating AI explanation...",
                            "timestamp": datetime.utcnow().isoformat()
                        })

                        # Build the prompt
                        system_prompt = """You are a medical AI assistant helping explain diagnostic results.
Your role is to:
- Explain the diagnosis clearly and accurately
- Provide context about what the results mean
- Suggest appropriate next steps
- Be empathetic and supportive
- Use professional medical language while remaining accessible

Important: Always emphasize that AI predictions should be reviewed by qualified healthcare professionals."""

                        if model_type == 'alzheimers':
                            prompt = f"""Based on multimodal analysis of brain MRI and clinical notes, our AI model predicts:

Diagnosis: {predicted_class}
Confidence: {confidence:.1%}

Class Probabilities:
"""
                            for class_name, prob in probabilities.items():
                                prompt += f"- {class_name}: {prob:.1%}\n"

                            if clinical_text:
                                prompt += f"\nClinical Context:\n{clinical_text[:500]}\n"

                            prompt += """
Please provide a clear, empathetic explanation of these results including:
1. What the diagnosis means
2. The significance of the confidence level
3. Recommended next steps
4. Important considerations

Keep the response concise (3-4 paragraphs) and accessible to patients while maintaining medical accuracy."""

                        elif model_type == 'epilepsy':
                            prompt = f"""Based on EEG analysis and clinical data, our AI model detects:

Detection Result: {predicted_class}
Confidence: {confidence:.1%}

Detection Probabilities:
"""
                            for class_name, prob in probabilities.items():
                                prompt += f"- {class_name}: {prob:.1%}\n"

                            if clinical_text:
                                prompt += f"\nClinical Context:\n{clinical_text[:500]}\n"

                            prompt += """
Please provide a clear, empathetic explanation of these EEG findings including:
1. What the detection result indicates
2. The clinical significance
3. Recommended follow-up actions
4. Important safety considerations

Keep the response concise (3-4 paragraphs) and accessible while maintaining medical accuracy."""

                        else:
                            prompt = f"Explain this medical diagnosis: {predicted_class} with {confidence:.1%} confidence."

                        # Stream from Ollama in real-time
                        loop = asyncio.get_event_loop()
                        with ThreadPoolExecutor() as executor:
                            for chunk in await loop.run_in_executor(
                                executor,
                                lambda: ollama_service.generate_stream(
                                    prompt=prompt,
                                    system_prompt=system_prompt,
                                    temperature=0.5
                                )
                            ):
                                accumulated_text += chunk
                                await websocket_manager.send_message(session_id, {
                                    "type": "ai_message",
                                    "content": accumulated_text,
                                    "isStreaming": True,
                                    "timestamp": datetime.utcnow().isoformat()
                                })

                        # Final message
                        await websocket_manager.send_message(session_id, {
                            "type": "ai_message",
                            "content": accumulated_text,
                            "isStreaming": False,
                            "timestamp": datetime.utcnow().isoformat()
                        })
                        return

                    else:
                        # Ollama not available, use template
                        response = create_template_response(model_type, predicted_class, confidence, probabilities)
                        for char in response:
                            accumulated_text += char
                            await websocket_manager.send_message(session_id, {
                                "type": "ai_message",
                                "content": accumulated_text,
                                "isStreaming": True,
                                "timestamp": datetime.utcnow().isoformat()
                            })
                            await asyncio.sleep(0.01)

                        await websocket_manager.send_message(session_id, {
                            "type": "ai_message",
                            "content": accumulated_text,
                            "isStreaming": False,
                            "timestamp": datetime.utcnow().isoformat()
                        })
                        return

        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            error_msg = f"I encountered an error: {str(e)}"
            for char in error_msg:
                accumulated_text += char
                await websocket_manager.send_message(session_id, {
                    "type": "ai_message",
                    "content": accumulated_text,
                    "isStreaming": True,
                    "timestamp": datetime.utcnow().isoformat()
                })
                await asyncio.sleep(0.01)

            await websocket_manager.send_message(session_id, {
                "type": "ai_message",
                "content": accumulated_text,
                "isStreaming": False,
                "timestamp": datetime.utcnow().isoformat()
            })
            return

    # Generic response - use Ollama streaming if available
    ollama_service = get_ollama_service()

    if ollama_service.is_available():
        context = f"You are a medical AI assistant with expertise in Alzheimer's disease and epilepsy diagnosis. You have access to multimodal diagnostic models (MRI+ClinicalBERT for Alzheimer's, EEG for epilepsy)."

        # Stream from Ollama in real-time
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as executor:
            for chunk in await loop.run_in_executor(
                executor,
                lambda: ollama_service.generate_stream(
                    prompt=content,
                    system_prompt=context,
                    temperature=0.6
                )
            ):
                accumulated_text += chunk
                await websocket_manager.send_message(session_id, {
                    "type": "ai_message",
                    "content": accumulated_text,
                    "isStreaming": True,
                    "timestamp": datetime.utcnow().isoformat()
                })

        # Final message
        await websocket_manager.send_message(session_id, {
            "type": "ai_message",
            "content": accumulated_text,
            "isStreaming": False,
            "timestamp": datetime.utcnow().isoformat()
        })
        return

    # Fallback template
    response = f"I understand you're asking about: {content}. "
    response += "I'm an AI diagnostic assistant. Please provide a study ID or ask about Alzheimer's or epilepsy diagnosis."

    for char in response:
        accumulated_text += char
        await websocket_manager.send_message(session_id, {
            "type": "ai_message",
            "content": accumulated_text,
            "isStreaming": True,
            "timestamp": datetime.utcnow().isoformat()
        })
        await asyncio.sleep(0.01)

    await websocket_manager.send_message(session_id, {
        "type": "ai_message",
        "content": accumulated_text,
        "isStreaming": False,
        "timestamp": datetime.utcnow().isoformat()
    })


async def generate_ai_response(content: str, study_id: Optional[str], db: Session) -> str:
    """
    Generate AI response based on user message using multimodal models
    Supports both Alzheimer's diagnosis and Epilepsy detection
    """
    from services.unified_diagnostic_service import get_unified_service

    # Check if message contains a prediction request
    prediction_keywords = ["predict", "diagnose", "classify", "analyze", "assessment", "evaluate"]
    is_prediction_request = any(keyword in content.lower() for keyword in prediction_keywords)

    # Get unified diagnostic service
    unified_service = get_unified_service()
    model_status = unified_service.get_model_status()

    # Check if any model is loaded
    any_model_loaded = model_status['alzheimers']['loaded'] or model_status['epilepsy']['loaded']

    if not any_model_loaded:
        response = "I understand you're asking about: " + content + ". "
        response += "However, the diagnostic models are not currently loaded. "
        response += "Please contact an administrator to load the models for AI-powered diagnostics."
        return response

    # Check if we have study data available for prediction
    if is_prediction_request and study_id:
        try:
            # Fetch study information from database
            study = db.query(Study).filter(Study.id == study_id).first()

            if study:
                # Extract clinical text from study
                clinical_text = extract_clinical_text_from_study(study)

                # Try to extract MRI path (for Alzheimer's)
                mri_path = extract_mri_path_from_study(study)

                # Try to extract EEG path (for Epilepsy)
                eeg_path = extract_eeg_path_from_study(study)

                # Determine which model to use based on available data
                if clinical_text and (mri_path or eeg_path):
                    # Run prediction using unified service (auto-routes to correct model)
                    prediction_result = unified_service.predict_auto(
                        clinical_text=clinical_text,
                        image_path=mri_path,
                        signal_path=eeg_path,
                        return_embeddings=False
                    )

                    # Format response with prediction results
                    model_type = prediction_result.get('model_type', 'unknown')
                    predicted_class = prediction_result.get('diagnosis', prediction_result.get('predicted_class', 'UNKNOWN'))
                    confidence = prediction_result['confidence']
                    probabilities = prediction_result['probabilities']

                    # Create response based on model type
                    if model_type == 'alzheimers':
                        response = f"Based on multimodal analysis of clinical notes and MRI scan:\n\n"
                        response += f"**Diagnosis: {predicted_class}**\n"
                        response += f"Confidence: {confidence:.1%}\n\n"
                        response += "Class Probabilities:\n"
                        response += f"- Cognitively Normal (CN): {probabilities.get('CN', 0):.1%}\n"
                        response += f"- Mild Cognitive Impairment (MCI): {probabilities.get('MCI', 0):.1%}\n"
                        response += f"- Alzheimer's Disease (AD): {probabilities.get('AD', 0):.1%}\n\n"

                        # Add interpretation
                        if predicted_class == "CN":
                            response += "The model indicates normal cognitive function based on the imaging and clinical data."
                        elif predicted_class == "MCI":
                            response += "The model suggests mild cognitive impairment. Regular monitoring and cognitive assessments are recommended."
                        else:  # AD
                            response += "The model indicates Alzheimer's Disease pattern. Further clinical evaluation and specialized care planning is recommended."

                    elif model_type == 'epilepsy':
                        response = f"Based on multimodal analysis of clinical notes and EEG recording:\n\n"
                        response += f"**Diagnosis: {predicted_class}**\n"
                        response += f"Confidence: {confidence:.1%}\n\n"
                        response += "Detection Results:\n"
                        for class_name, prob in probabilities.items():
                            response += f"- {class_name}: {prob:.1%}\n"
                        response += "\n"
                        response += "Note: Epilepsy model is currently in development."

                    else:
                        response = f"Diagnosis: {predicted_class} (Confidence: {confidence:.1%})"

                    return response
                else:
                    missing_data = []
                    if not clinical_text:
                        missing_data.append("clinical notes")
                    if not mri_path and not eeg_path:
                        missing_data.append("MRI or EEG data")

                    response = "I found the study but couldn't extract the required data. "
                    response += f"Missing: {', '.join(missing_data)}. "
                    response += "Please ensure the study has both clinical notes and either brain MRI images or EEG recordings uploaded."
                    return response
            else:
                response = "I couldn't find the study you're referring to. "
                response += "Please provide a valid study ID or upload new imaging data."
                return response

        except NotImplementedError as e:
            logger.error(f"Model not implemented: {str(e)}")
            response = "The requested diagnostic model is not yet available. "
            response += "Please contact an administrator for more information."
            return response
        except Exception as e:
            logger.error(f"Error during multimodal prediction: {str(e)}")
            response = f"I encountered an error while processing the prediction: {str(e)}. "
            response += "Please try again or contact support if the issue persists."
            return response

    # Generic response for non-prediction queries
    response = f"I understand you're asking about: {content}. "

    if "epilepsy" in content.lower():
        response += "I'm trained for Alzheimer's disease diagnosis using multimodal analysis. "
        response += "For epilepsy assessment, please consult with a neurologist specialized in epilepsy."
    elif "simulation" in content.lower() or "brain" in content.lower():
        response += "I can analyze brain MRI scans combined with clinical notes to predict Alzheimer's disease risk. "
        response += "To get a diagnosis, please provide a study ID or upload MRI data with clinical notes."
    elif "alzheimer" in content.lower() or "dementia" in content.lower() or "cognitive" in content.lower():
        response += "I specialize in Alzheimer's disease diagnosis using ClinicalBERT and 3D ResNet analysis. "
        response += "I can classify patients as Cognitively Normal (CN), Mild Cognitive Impairment (MCI), or Alzheimer's Disease (AD). "
        response += "Please provide a study ID to analyze, or ask me how to upload new data."
    else:
        response += "I'm an AI diagnostic assistant trained to analyze brain MRI scans and clinical notes for Alzheimer's disease detection. "
        response += "You can ask me to predict, diagnose, or analyze a patient's data by providing a study ID."

    return response


async def generate_ai_response_with_streaming(
    content: str,
    study_id: Optional[str],
    db: Session,
    session_id: str,
    websocket_manager: BrainAssistantConnectionManager
) -> str:
    """
    Generate AI response with real-time progress streaming via WebSocket.

    Args:
        content: User message content
        study_id: Optional study ID to analyze
        db: Database session
        session_id: WebSocket session ID for progress updates
        websocket_manager: WebSocket connection manager

    Returns:
        str: Final AI response text
    """
    from services.unified_diagnostic_service import get_unified_service
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    # Check if message contains a prediction request
    prediction_keywords = ["predict", "diagnose", "classify", "analyze", "assessment", "evaluate"]
    is_prediction_request = any(keyword in content.lower() for keyword in prediction_keywords)

    # Get unified diagnostic service
    unified_service = get_unified_service()
    model_status = unified_service.get_model_status()

    # Check if any model is loaded
    any_model_loaded = model_status['alzheimers']['loaded'] or model_status['epilepsy']['loaded']

    if not any_model_loaded:
        response = "I understand you're asking about: " + content + ". "
        response += "However, the diagnostic models are not currently loaded. "
        response += "Please contact an administrator to load the models for AI-powered diagnostics."
        return response

    # Check if we have study data available for prediction
    if is_prediction_request and study_id:
        try:
            # Send progress: Fetching study
            await websocket_manager.send_message(session_id, {
                "type": "prediction_progress",
                "stage": "fetching_study",
                "progress": 10,
                "message": "Fetching study data...",
                "timestamp": datetime.utcnow().isoformat()
            })

            # Fetch study information from database
            study = db.query(Study).filter(Study.id == study_id).first()

            if study:
                # Send progress: Extracting data
                await websocket_manager.send_message(session_id, {
                    "type": "prediction_progress",
                    "stage": "extracting_data",
                    "progress": 20,
                    "message": "Extracting clinical data and imaging files...",
                    "timestamp": datetime.utcnow().isoformat()
                })

                # Extract clinical text from study
                clinical_text = extract_clinical_text_from_study(study)

                # Try to extract MRI path (for Alzheimer's)
                mri_path = extract_mri_path_from_study(study)

                # Try to extract EEG path (for Epilepsy)
                eeg_path = extract_eeg_path_from_study(study)

                # Determine which model to use based on available data
                if clinical_text and (mri_path or eeg_path):
                    # Classify intent
                    intent = classify_diagnostic_intent(study)

                    # Send progress: Running prediction
                    await websocket_manager.send_message(session_id, {
                        "type": "prediction_progress",
                        "stage": "running_inference",
                        "progress": 40,
                        "message": f"Running {intent} diagnostic model...",
                        "timestamp": datetime.utcnow().isoformat()
                    })

                    # Run prediction in background thread (blocking I/O)
                    loop = asyncio.get_event_loop()
                    with ThreadPoolExecutor() as executor:
                        prediction_result = await loop.run_in_executor(
                            executor,
                            lambda: unified_service.predict_auto(
                                clinical_text=clinical_text,
                                image_path=mri_path,
                                signal_path=eeg_path,
                                return_embeddings=False
                            )
                        )

                    # Send progress: Processing results
                    await websocket_manager.send_message(session_id, {
                        "type": "prediction_progress",
                        "stage": "processing_results",
                        "progress": 80,
                        "message": "Processing prediction results...",
                        "timestamp": datetime.utcnow().isoformat()
                    })

                    # Format response with prediction results
                    model_type = prediction_result.get('model_type', 'unknown')
                    predicted_class = prediction_result.get('diagnosis', prediction_result.get('predicted_class', 'UNKNOWN'))
                    confidence = prediction_result['confidence']
                    probabilities = prediction_result['probabilities']

                    # Send progress: Complete
                    await websocket_manager.send_message(session_id, {
                        "type": "prediction_progress",
                        "stage": "complete",
                        "progress": 100,
                        "message": "Prediction complete!",
                        "timestamp": datetime.utcnow().isoformat()
                    })

                    # Generate AI-powered explanation using Ollama
                    try:
                        from services.ollama_service import get_ollama_service
                        ollama_service = get_ollama_service()

                        if ollama_service.is_available():
                            # Send progress: Generating explanation
                            await websocket_manager.send_message(session_id, {
                                "type": "prediction_progress",
                                "stage": "generating_explanation",
                                "progress": 90,
                                "message": "Generating AI explanation...",
                                "timestamp": datetime.utcnow().isoformat()
                            })

                            # Generate natural language explanation with Ollama
                            loop = asyncio.get_event_loop()
                            with ThreadPoolExecutor() as executor:
                                explanation = await loop.run_in_executor(
                                    executor,
                                    lambda: ollama_service.explain_diagnosis(
                                        model_type=model_type,
                                        diagnosis=predicted_class,
                                        confidence=confidence,
                                        probabilities=probabilities,
                                        clinical_context=clinical_text[:500] if clinical_text else None
                                    )
                                )

                            if explanation:
                                response = explanation
                            else:
                                # Fallback to template if Ollama fails
                                response = create_template_response(model_type, predicted_class, confidence, probabilities)
                        else:
                            # Ollama not available, use template
                            logger.info("Ollama not available, using template response")
                            response = create_template_response(model_type, predicted_class, confidence, probabilities)

                    except Exception as e:
                        logger.error(f"Error generating Ollama explanation: {str(e)}")
                        # Fallback to template
                        response = create_template_response(model_type, predicted_class, confidence, probabilities)

                    return response
                else:
                    missing_data = []
                    if not clinical_text:
                        missing_data.append("clinical notes")
                    if not mri_path and not eeg_path:
                        missing_data.append("MRI or EEG data")

                    response = "I found the study but couldn't extract the required data. "
                    response += f"Missing: {', '.join(missing_data)}. "
                    response += "Please ensure the study has both clinical notes and either brain MRI images or EEG recordings uploaded."
                    return response
            else:
                response = "I couldn't find the study you're referring to. "
                response += "Please provide a valid study ID or upload new imaging data."
                return response

        except NotImplementedError as e:
            logger.error(f"Model not implemented: {str(e)}")
            response = "The requested diagnostic model is not yet available. "
            response += "Please contact an administrator for more information."
            return response
        except Exception as e:
            logger.error(f"Error during multimodal prediction: {str(e)}")
            response = f"I encountered an error while processing the prediction: {str(e)}. "
            response += "Please try again or contact support if the issue persists."
            return response

    # Generic response for non-prediction queries - use Ollama if available
    try:
        from services.ollama_service import get_ollama_service
        ollama_service = get_ollama_service()

        if ollama_service.is_available():
            # Use Ollama for conversational Q&A
            context = f"You are a medical AI assistant with expertise in Alzheimer's disease and epilepsy diagnosis. You have access to multimodal diagnostic models (MRI+ClinicalBERT for Alzheimer's, EEG for epilepsy)."

            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor() as executor:
                response = await loop.run_in_executor(
                    executor,
                    lambda: ollama_service.answer_question(
                        question=content,
                        context=context
                    )
                )

            if response:
                return response
            # Else fall through to template

    except Exception as e:
        logger.error(f"Error using Ollama for Q&A: {str(e)}")
        # Fall through to template

    # Template fallback
    response = f"I understand you're asking about: {content}. "

    if "epilepsy" in content.lower():
        response += "I'm trained for both Alzheimer's disease and epilepsy diagnosis using multimodal analysis. "
        response += "For assessment, please provide a study ID with EEG data and clinical notes."
    elif "simulation" in content.lower() or "brain" in content.lower():
        response += "I can analyze brain MRI scans combined with clinical notes to predict Alzheimer's disease risk. "
        response += "To get a diagnosis, please provide a study ID or upload MRI data with clinical notes."
    elif "alzheimer" in content.lower() or "dementia" in content.lower() or "cognitive" in content.lower():
        response += "I specialize in Alzheimer's disease diagnosis using ClinicalBERT and 3D ResNet analysis. "
        response += "I can classify patients as Cognitively Normal (CN), Mild Cognitive Impairment (MCI), or Alzheimer's Disease (AD). "
        response += "Please provide a study ID to analyze, or ask me how to upload new data."
    else:
        response += "I'm an AI diagnostic assistant trained to analyze brain MRI scans and clinical notes for Alzheimer's disease detection. "
        response += "You can ask me to predict, diagnose, or analyze a patient's data by providing a study ID."

    return response


def classify_diagnostic_intent(study: Study) -> str:
    """
    Classify the diagnostic intent based on study modality.

    Args:
        study: Study object with associated MRI scans or EEG recordings

    Returns:
        str: 'alzheimers', 'epilepsy', or 'unknown'
    """
    # Check for MRI data (Alzheimer's diagnosis)
    if study.mri_scans and len(study.mri_scans) > 0:
        return "alzheimers"

    # Check for EEG data (Epilepsy detection)
    elif study.eeg_recordings and len(study.eeg_recordings) > 0:
        return "epilepsy"

    # No recognizable modality
    else:
        return "unknown"


def create_template_response(model_type: str, predicted_class: str, confidence: float, probabilities: Dict) -> str:
    """Create template response when Ollama is not available."""
    if model_type == 'alzheimers':
        response = f"Based on multimodal analysis of clinical notes and MRI scan:\n\n"
        response += f"**Diagnosis: {predicted_class}**\n"
        response += f"Confidence: {confidence:.1%}\n\n"
        response += "Class Probabilities:\n"
        response += f"- Cognitively Normal (CN): {probabilities.get('CN', 0):.1%}\n"
        response += f"- Mild Cognitive Impairment (MCI): {probabilities.get('MCI', 0):.1%}\n"
        response += f"- Alzheimer's Disease (AD): {probabilities.get('AD', 0):.1%}\n\n"

        # Add interpretation
        if predicted_class == "CN":
            response += "The model indicates normal cognitive function based on the imaging and clinical data."
        elif predicted_class == "MCI":
            response += "The model suggests mild cognitive impairment. Regular monitoring and cognitive assessments are recommended."
        else:  # AD
            response += "The model indicates Alzheimer's Disease pattern. Further clinical evaluation and specialized care planning is recommended."

    elif model_type == 'epilepsy':
        response = f"Based on EEG analysis:\n\n"
        response += f"**Detection Result: {predicted_class}**\n"
        response += f"Confidence: {confidence:.1%}\n\n"
        response += "Detection Probabilities:\n"
        for class_name, prob in probabilities.items():
            response += f"- {class_name.title()}: {prob:.1%}\n"

    else:
        response = f"Diagnosis: {predicted_class} (Confidence: {confidence:.1%})"

    return response


def extract_clinical_text_from_study(study: Study) -> Optional[str]:
    """Extract clinical text from study for multimodal prediction"""
    # Combine all available clinical text from the study
    text_parts = []

    # Add diagnosis description (most important)
    if study.diagnosis_description:
        text_parts.append(f"Diagnosis: {study.diagnosis_description}")

    # Add study description
    if study.description:
        text_parts.append(f"Description: {study.description}")

    # Add clinical notes
    if study.notes:
        text_parts.append(f"Notes: {study.notes}")

    # Add referring physician notes if available
    if study.referring_physician:
        text_parts.append(f"Referring Physician: {study.referring_physician}")

    # Combine all text
    combined_text = " | ".join(text_parts) if text_parts else None

    # If no study-level clinical text, check EEG recordings for clinical notes
    if not combined_text and study.eeg_recordings:
        eeg_notes = []
        for eeg in study.eeg_recordings:
            if eeg.clinical_notes:
                eeg_notes.append(eeg.clinical_notes)
        if eeg_notes:
            combined_text = " | ".join(eeg_notes)

    return combined_text


def extract_mri_path_from_study(study: Study) -> Optional[str]:
    """Extract MRI file path from study for multimodal prediction"""
    # Get the first available MRI scan from the study
    if study.mri_scans and len(study.mri_scans) > 0:
        # Return the file_path from the first MRI scan
        mri_scan = study.mri_scans[0]
        if hasattr(mri_scan, 'file_path') and mri_scan.file_path:
            return mri_scan.file_path
        elif hasattr(mri_scan, 'filepath') and mri_scan.filepath:
            return mri_scan.filepath
        elif hasattr(mri_scan, 'dicom_path') and mri_scan.dicom_path:
            return mri_scan.dicom_path

    return None


def extract_eeg_path_from_study(study: Study) -> Optional[str]:
    """Extract EEG file path from study for multimodal prediction"""
    # Get the first available EEG recording from the study
    if study.eeg_recordings and len(study.eeg_recordings) > 0:
        # Return the file_path from the first EEG recording
        eeg_recording = study.eeg_recordings[0]
        if hasattr(eeg_recording, 'file_path') and eeg_recording.file_path:
            return eeg_recording.file_path
        elif hasattr(eeg_recording, 'filepath') and eeg_recording.filepath:
            return eeg_recording.filepath

    return None


def should_run_simulation(content: str) -> bool:
    """
    Determine if a simulation should be triggered based on message content
    """
    simulation_keywords = ["simulation", "simulate", "brain", "epilepsy", "seizure", "dynamics", "network", "activity"]
    return any(keyword in content.lower() for keyword in simulation_keywords)


async def trigger_simulation(
    session_id: str,
    study_id: Optional[str],
    websocket_manager: BrainAssistantConnectionManager,
    db: Session
):
    """
    Trigger a TVB simulation based on context
    """
    # Default simulation config
    config = {
        "model": "jansen-rit",
        "duration": 10000,  # 10 seconds
        "samplingRate": 1000
    }

    await handle_start_simulation(
        session_id=session_id,
        config=config,
        study_id=study_id,
        websocket_manager=websocket_manager,
        db=db
    )


async def get_connectivity_data(study_id: Optional[str], db: Session) -> dict:
    """
    Get connectivity data for visualization
    TODO: Fetch actual connectivity from database
    """
    # === TEMPORARY TEST CODE - REMOVE AFTER TESTING ===
    # Using mock data for testing TVB simulation
    # Set use_test_data to False to use production code
    use_test_data = True  # Toggle this for testing

    if use_test_data:
        try:
            from app.test_utils.mock_tvb_simulator import get_mock_connectivity_data
            return get_mock_connectivity_data()
        except ImportError:
            pass  # Fall through to original implementation
    # === END TEST CODE ===

    # Original placeholder connectivity data - keep this for production
    return {
        "regions": [
            {"id": "region_0", "name": "Left Hippocampus", "position": [-30, -10, -20], "color": "#3498db"},
            {"id": "region_1", "name": "Right Hippocampus", "position": [30, -10, -20], "color": "#3498db"},
            {"id": "region_2", "name": "Left Amygdala", "position": [-25, 0, -15], "color": "#e74c3c"},
            {"id": "region_3", "name": "Right Amygdala", "position": [25, 0, -15], "color": "#e74c3c"},
            {"id": "region_4", "name": "Left Temporal", "position": [-40, -5, 0], "color": "#2ecc71"},
            {"id": "region_5", "name": "Right Temporal", "position": [40, -5, 0], "color": "#2ecc71"},
            {"id": "region_6", "name": "Frontal Lobe", "position": [0, 30, 20], "color": "#f39c12"},
            {"id": "region_7", "name": "Parietal Lobe", "position": [0, -20, 30], "color": "#9b59b6"}
        ],
        "connections": [
            {"source": "region_0", "target": "region_1", "weight": 0.8},
            {"source": "region_0", "target": "region_2", "weight": 0.6},
            {"source": "region_1", "target": "region_3", "weight": 0.6},
            {"source": "region_2", "target": "region_3", "weight": 0.7},
            {"source": "region_4", "target": "region_0", "weight": 0.5},
            {"source": "region_5", "target": "region_1", "weight": 0.5},
            {"source": "region_6", "target": "region_4", "weight": 0.4},
            {"source": "region_6", "target": "region_5", "weight": 0.4},
            {"source": "region_7", "target": "region_6", "weight": 0.3}
        ]
    }


# Admin endpoints for monitoring (require authentication)
@router.get("/ws/brain-assistant/sessions")
async def get_active_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get list of active WebSocket sessions
    Requires authentication
    """
    # Optional: Check if user has admin privileges
    # if not hasattr(current_user, 'is_superuser') or not current_user.is_superuser:
    #     raise HTTPException(
    #         status_code=status.HTTP_403_FORBIDDEN,
    #         detail="Admin access required"
    #     )

    return {
        "sessions": manager.get_active_sessions(),
        "total": len(manager.active_connections),
        "requested_by": str(current_user.id)  # Use id instead of user_uid
    }


@router.post("/ws/brain-assistant/broadcast")
async def broadcast_message(
    message: dict,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Broadcast a message to all connected clients
    Requires authentication
    """
    # Optional: Check if user has admin privileges
    # if not hasattr(current_user, 'is_superuser') or not current_user.is_superuser:
    #     raise HTTPException(
    #         status_code=status.HTTP_403_FORBIDDEN,
    #         detail="Admin access required"
    #     )

    logger.info(f"User {current_user.id} broadcasting message to all sessions")
    await manager.broadcast(message)
    return {
        "status": "broadcasted",
        "recipients": len(manager.active_connections),
        "broadcaster": str(current_user.id)  # Use id instead of user_uid
    }