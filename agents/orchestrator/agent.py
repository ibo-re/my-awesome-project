# agents/orchestrator/agent.py
from typing import Dict, Any, List, Optional
import json
import time
from celery import chain, group
import redis

from ..base_agent import BaseAgent
from .routing import RequestRouter
from database.repositories.study_repository import StudyRepository
from database.repositories.patient_repository import PatientRepository
from backend.services.orchestrator import OrchestrationService
from sqlalchemy.exc import SQLAlchemyError

class OrchestratorAgent(BaseAgent):
    """
    Orchestration agent that coordinates the workflow between all other agents.
    Routes requests to appropriate agents and manages the overall processing pipeline.
    Integrates with database to validate files and studies, and update study status.
    """
    
    def __init__(self, 
                 config: Dict[str, Any],
                 agent_registry: Dict[str, Any],
                 orchestration_service: OrchestrationService,
                 redis_client: Optional[redis.Redis] = None):
        """
        Initialize the orchestrator agent.
        
        Args:
            config: Dictionary containing agent configuration
            agent_registry: Dictionary mapping agent names to agent instances/tasks
            orchestration_service: Service for backend database interactions
            redis_client: Optional Redis client for state persistence
        """
        super().__init__(name="orchestrator", config=config)
        self.agent_registry = agent_registry
        self.orchestration_service = orchestration_service
        self.router = RequestRouter(agent_registry)
        self.redis_client = redis_client or self._setup_redis()
        
        # For tracking active requests
        self.active_requests = set()
        
        self.logger.info("Orchestrator agent initialized with registry of {} agents".format(
            len(self.agent_registry)))
            
    def _setup_redis(self) -> redis.Redis:
        """Set up Redis connection for state persistence."""
        redis_config = self.config.get('redis', {
            'host': 'localhost',
            'port': 6379,
            'db': 0
        })
        
        return redis.Redis(
            host=redis_config['host'],
            port=redis_config['port'],
            db=redis_config['db'],
            decode_responses=True
        )
    
    def load_model(self):
        """
        Orchestrator doesn't have a model to load, but we implement
        this method to satisfy the abstract base class.
        """
        self.logger.info("No model to load for orchestrator agent")
        return True
    
    async def process(self, data: Dict[str, Any], study_repo: StudyRepository, patient_repo: PatientRepository) -> Dict[str, Any]:
        """
        Process incoming requests by routing to appropriate agents.
        
        Args:
            data: Input data containing request information
                Required keys:
                - request_id: Unique identifier for this request
                - files: List of file information (path as scan_uid/recording_uid, type as mri/eeg)
            study_repo: StudyRepository for database access
            patient_repo: PatientRepository for patient validation
                
        Returns:
            Dictionary with processing pipeline and status information
        """
        request_id = data.get('request_id')
        if not request_id:
            raise ValueError("Request ID is required")
            
        # Track this request
        self.active_requests.add(request_id)
        self._save_request_state(request_id, {'status': 'received', 'timestamp': time.time()})
        
        try:
            # Validate input data against database
            await self._validate_input(data, study_repo, patient_repo)
            
            # Fetch study and file metadata
            metadata = await self._build_metadata(data, study_repo)
            
            # Route the request to determine processing pipeline
            routing_result = self.router.route_request(data)
            routing_result['metadata'].update(metadata)
            pipeline = routing_result['pipeline']
            
            # Update study status to QUEUED
            for file_info in data['files']:
                study = await study_repo.get_study_by_file_id(file_info['path'])
                if study:
                    await study_repo.update_study_status(study.id, 'QUEUED')
            
            # Save the pipeline information
            self._save_request_state(request_id, {
                'status': 'routed',
                'timestamp': time.time(),
                'pipeline': str(pipeline),
                'metadata': routing_result['metadata']
            })
            
            # Execute the pipeline asynchronously
            result = pipeline.apply_async(
                kwargs={'request_id': request_id},
                link=self._on_pipeline_success.s(request_id=request_id),
                link_error=self._on_pipeline_failure.s(request_id=request_id)
            )
            
            # Update study status to IN_PROGRESS
            for file_info in data['files']:
                study = await study_repo.get_study_by_file_id(file_info['path'])
                if study:
                    await study_repo.update_study_status(study.id, 'IN_PROGRESS')
            
            return {
                'request_id': request_id,
                'status': 'accepted',
                'task_id': result.id,
                'pipeline': routing_result,
                'timestamp': time.time()
            }
        
        except (ValueError, FileNotFoundError, SQLAlchemyError) as e:
            self._save_request_state(request_id, {
                'status': 'failed',
                'timestamp': time.time(),
                'error': str(e)
            })
            self.active_requests.remove(request_id)
            raise
    
    async def _validate_input(self, data: Dict[str, Any], study_repo: StudyRepository, patient_repo: PatientRepository):
        """Validate input data format and required fields against database."""
        if 'files' not in data or not isinstance(data['files'], list):
            raise ValueError("Input must contain 'files' list")
            
        if not data['files']:
            raise ValueError("No files provided for processing")
            
        for file_info in data['files']:
            if 'path' not in file_info:
                raise ValueError(f"Missing 'path' in file info: {file_info}")
                
            if 'type' not in file_info or file_info['type'] not in ['mri', 'eeg']:
                raise ValueError(f"Invalid or missing 'type' in file info: {file_info}")
                
            # Validate file exists in database
            file_data = await study_repo.get_file_info(file_info['path'])
            if not file_data:
                raise FileNotFoundError(f"File with ID {file_info['path']} not found in database")
                
            # Validate study
            study = await study_repo.get_study_by_file_id(file_info['path'])
            if not study:
                raise ValueError(f"No study found for file ID {file_info['path']}")
                
            # Validate patient
            patient = await patient_repo.get_by_id(study.patient_id)
            if not patient:
                raise ValueError(f"Patient with ID {study.patient_id} not found for file ID {file_info['path']}")
    
    async def _build_metadata(self, data: Dict[str, Any], study_repo: StudyRepository) -> Dict[str, Any]:
        """Build metadata for the processing pipeline from database."""
        metadata = {}
        for file_info in data['files']:
            file_id = file_info['path']
            file_data = await study_repo.get_file_info(file_id)
            study = await study_repo.get_study_by_file_id(file_id)
            
            if file_data and study:
                metadata[file_id] = {
                    'study_id': str(study.id),
                    'patient_id': study.patient_id,
                    'file_type': file_data.get('file_type'),
                    'acquisition_date': study.acquisition_date.isoformat() if study.acquisition_date else None
                }
                
                if file_data['file_type'] == 'mri':
                    mri_result = await study_repo.db.execute(
                        study_repo.db.query(study_repo.MriScan).filter(study_repo.MriScan.scan_uid == file_id)
                    )
                    mri_scan = mri_result.scalars().first()
                    if mri_scan and mri_scan.sequences:
                        metadata[file_id]['sequence_type'] = (
                            mri_scan.sequences[0].sequence_type.value 
                            if mri_scan.sequences[0].sequence_type else 'unknown'
                        )
                
                elif file_data['file_type'] == 'eeg':
                    eeg_result = await study_repo.db.execute(
                        study_repo.db.query(study_repo.EegRecording).filter(study_repo.EegRecording.recording_uid == file_id)
                    )
                    eeg_recording = eeg_result.scalars().first()
                    if eeg_recording:
                        metadata[file_id].update({
                            'recording_type': eeg_recording.recording_type.value if eeg_recording.recording_type else 'unknown',
                            'duration_seconds': eeg_recording.duration,
                            'channel_count': len(eeg_recording.channels) if eeg_recording.channels else None,
                            'sampling_rate': eeg_recording.sampling_rate
                        })
        
        return metadata
    
    def _on_pipeline_success(self, result, request_id):
        """Callback for successful pipeline completion."""
        self.logger.info(f"Request {request_id} completed successfully")
        
        # Update study status to COMPLETED
        async def update_study_status():
            study_repo = StudyRepository(self.orchestration_service.db)
            for file_id in result.get('file_ids', []):
                study = await study_repo.get_study_by_file_id(file_id)
                if study:
                    await study_repo.update_study_status(study.id, 'COMPLETED')
        
        # Run async update in event loop
        import asyncio
        asyncio.run(update_study_status())
        
        self._save_request_state(request_id, {
            'status': 'completed',
            'timestamp': time.time(),
            'result_summary': result.get('summary', {})
        })
        self.active_requests.remove(request_id)
        
        return {
            'request_id': request_id,
            'status': 'completed',
            'timestamp': time.time()
        }
    
    def _on_pipeline_failure(self, request, exc, traceback, request_id):
        """Callback for pipeline failure."""
        self.logger.error(f"Request {request_id} failed: {str(exc)}")
        
        # Update study status to FAILED
        async def update_study_status():
            study_repo = StudyRepository(self.orchestration_service.db)
            for file_id in request.get('file_ids', []):
                study = await study_repo.get_study_by_file_id(file_id)
                if study:
                    await study_repo.update_study_status(study.id, 'FAILED')
        
        # Run async update in event loop
        import asyncio
        asyncio.run(update_study_status())
        
        self._save_request_state(request_id, {
            'status': 'failed',
            'timestamp': time.time(),
            'error': str(exc)
        })
        self.active_requests.remove(request_id)
        
        return {
            'request_id': request_id,
            'status': 'failed',
            'error': str(exc),
            'timestamp': time.time()
        }
    
    def _save_request_state(self, request_id: str, state: Dict[str, Any]):
        """Save request state to Redis."""
        if self.redis_client:
            key = f"request:{request_id}"
            # Merge with existing state if any
            existing = self.redis_client.get(key)
            if existing:
                try:
                    existing_state = json.loads(existing)
                    existing_state.update(state)
                    state = existing_state
                except json.JSONDecodeError:
                    pass
                
            self.redis_client.set(key, json.dumps(state))
            # Set expiration to 7 days
            self.redis_client.expire(key, 60 * 60 * 24 * 7)
    
    def get_request_status(self, request_id: str) -> Dict[str, Any]:
        """Get the current status of a request."""
        if not self.redis_client:
            return {'error': 'Redis not available'}
            
        key = f"request:{request_id}"
        state = self.redis_client.get(key)
        
        if not state:
            return {'error': 'Request not found', 'request_id': request_id}
            
        try:
            return json.loads(state)
        except json.JSONDecodeError:
            return {'error': 'Invalid state data', 'request_id': request_id}
    
    def cancel_request(self, request_id: str) -> Dict[str, Any]:
        """
        Cancel an active request if possible.
        
        Args:
            request_id: ID of the request to cancel
            
        Returns:
            Status of the cancellation attempt
        """
        if request_id not in self.active_requests:
            return {'status': 'not_found', 'request_id': request_id}
            
        # Update study status to CANCELLED
        async def update_study_status():
            study_repo = StudyRepository(self.orchestration_service.db)
            state = self.get_request_status(request_id)
            for file_id in state.get('metadata', {}).keys():
                study = await study_repo.get_study_by_file_id(file_id)
                if study:
                    await study_repo.update_study_status(study.id, 'CANCELLED')
        
        # Run async update
        import asyncio
        asyncio.run(update_study_status())
        
        state = self.get_request_status(request_id)
        if 'task_id' in state:
            # Cancel the Celery task (commented as implementation-specific)
            # app.control.revoke(state['task_id'], terminate=True)
            
            self._save_request_state(request_id, {
                'status': 'cancelled',
                'timestamp': time.time()
            })
            
            self.active_requests.remove(request_id)
            return {'status': 'cancelled', 'request_id': request_id}
        else:
            return {'status': 'cannot_cancel', 'request_id': request_id, 'reason': 'No task ID found'}