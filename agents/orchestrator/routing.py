# agents/orchestrator/routing.py
from typing import Dict, List, Any, Optional, Union
from celery import chain, group
import logging
from enum import Enum, auto
import torch  # Make sure this is actually needed for the fuse_eeg_features function

# Import preprocessing pipeline
from preprocessing.pipeline import PreprocessingPipeline

def fuse_eeg_features(eeg_features, mri_features):
    return torch.cat([eeg_features, mri_features], dim=1)

class FileType(Enum):
    """Enumeration of supported file types."""
    MRI = "mri"
    EEG = "eeg"
    TEXT = "text"
    UNKNOWN = "unknown"

class Priority(Enum):
    """Request priority levels."""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class RequestRouter:
    """
    Routes incoming requests to appropriate agents based on data types.
    Determines the processing pipeline for each request.
    """
    
    def __init__(self, agent_registry: Dict[str, Any], preprocessing_config: Dict[str, Any] = None, cache_dir: Optional[str] = None):
        """
        Initialize the request router.
        
        Args:
            agent_registry: Dictionary mapping agent names to agent instances/tasks
            preprocessing_config: Configuration dictionary for preprocessing
            cache_dir: Directory for caching preprocessing results
        """
        self.agent_registry = agent_registry
        self.logger = logging.getLogger("agent.orchestrator.router")
        
        # Initialize preprocessing pipeline
        self.preprocessing_pipeline = PreprocessingPipeline(
            config=preprocessing_config or {},
            cache_dir=cache_dir
        )
        
        # Set up preprocessing steps for each modality
        self._setup_preprocessing_steps()
        
    def _setup_preprocessing_steps(self):
        """
        Configure standard preprocessing steps for each modality.
        These can be overridden for specific requests.
        """
        # Store standard preprocessing configurations for each modality
        self.standard_preprocessing = {}
        
        # MRI preprocessing steps
        self.standard_preprocessing['mri'] = []
        try:
            from preprocessing.mri.skull_strip import skull_strip
            from preprocessing.mri.normalization import normalize_intensity
            self.standard_preprocessing['mri'].extend([
                {'function': skull_strip, 'name': 'skull_stripping'},
                {'function': normalize_intensity, 'name': 'intensity_normalization'}
            ])
        except ImportError as e:
            self.logger.warning(f"Could not import MRI preprocessing modules: {e}")
        
        # EEG preprocessing steps
        self.standard_preprocessing['eeg'] = []
        try:
            from preprocessing.eeg.filtering import bandpass_filter
            from preprocessing.eeg.artifact_removal import remove_artifacts
            self.standard_preprocessing['eeg'].extend([
                {'function': bandpass_filter, 'name': 'bandpass_filtering'},
                {'function': remove_artifacts, 'name': 'artifact_removal'}
            ])
        except ImportError as e:
            self.logger.warning(f"Could not import EEG preprocessing modules: {e}")
        
        # Text preprocessing steps
        self.standard_preprocessing['text'] = []
        try:
            from preprocessing.text.tokenizer import tokenize
            from preprocessing.text.preprocessing import preprocess_text
            self.standard_preprocessing['text'].extend([
                {'function': preprocess_text, 'name': 'text_preprocessing'},
                {'function': tokenize, 'name': 'tokenization'}
            ])
        except ImportError as e:
            self.logger.warning(f"Could not import text preprocessing modules: {e}")
    
    def route_request(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Determine processing pipeline based on input data types.
        
        Args:
            data: Dictionary containing request information
                Required keys:
                - request_id: Unique identifier for this request
                - files: List of file information (paths, types)
                
        Returns:
            Dictionary with routing decisions and processing steps
        """
        # Extract request information
        request_id = data.get('request_id')
        priority = data.get('priority', Priority.NORMAL.value)
        run_simulation = data.get('run_simulation', False)
        
        # Identify data types in the request
        file_types = self._identify_file_types(data['files'])
        
        # Determine which agents to involve
        has_mri = FileType.MRI.value in file_types
        has_eeg = FileType.EEG.value in file_types
        has_text = FileType.TEXT.value in file_types
        
        # Configure preprocessing pipeline based on the data types
        self._configure_preprocessing_pipeline(data, file_types)
        
        # Construct the pipeline
        pipeline_steps = self._construct_pipeline(
            has_mri=has_mri,
            has_eeg=has_eeg,
            has_text=has_text,
            run_simulation=run_simulation,
            data=data
        )
        
        # Combine steps into a Celery chain
        pipeline = chain(*[step for step in pipeline_steps if step is not None])
        
        return {
            'pipeline': pipeline,
            'metadata': {
                'request_id': request_id,
                'priority': priority,
                'data_types': {
                    'mri': has_mri,
                    'eeg': has_eeg,
                    'text': has_text
                },
                'run_simulation': run_simulation
            }
        }
    
    def _identify_file_types(self, files: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Group files by their type.
        
        Args:
            files: List of file information dictionaries
            
        Returns:
            Dictionary mapping file types to lists of files
        """
        file_types = {}
        
        for file_info in files:
            file_type = file_info.get('type', FileType.UNKNOWN.value)
            
            if file_type not in file_types:
                file_types[file_type] = []
                
            file_types[file_type].append(file_info)
            
        return file_types
    
    def _configure_preprocessing_pipeline(self, data: Dict[str, Any], file_types: Dict[str, List[Dict[str, Any]]]):
        """
        Configure preprocessing pipeline steps based on the files in the request.
        
        Args:
            data: Original request data
            file_types: Dictionary mapping file types to lists of files
        """
        # Reset pipeline steps
        self.preprocessing_pipeline.steps = []
        
        # Custom preprocessing override from request
        custom_preprocessing = data.get('preprocessing_config', {})
        
        # Add preprocessing steps for each modality
        for modality in file_types.keys():
            if modality == FileType.UNKNOWN.value:
                continue
                
            # Check if we have custom preprocessing for this modality
            if modality in custom_preprocessing:
                # Use custom preprocessing steps
                custom_steps = custom_preprocessing[modality]
                for step in custom_steps:
                    if callable(step.get('function')):
                        self.preprocessing_pipeline.add_step(
                            step['function'], 
                            modality, 
                            step.get('name')
                        )
            else:
                # Use standard preprocessing steps
                for step in self.standard_preprocessing.get(modality, []):
                    self.preprocessing_pipeline.add_step(
                        step['function'], 
                        modality, 
                        step.get('name')
                    )
    
    def _construct_pipeline(self, 
                            has_mri: bool, 
                            has_eeg: bool, 
                            has_text: bool,
                            run_simulation: bool,
                            data: Dict[str, Any]) -> List[Any]:
        """
        Construct the processing pipeline based on available data types.
        
        Args:
            has_mri: Whether MRI data is present
            has_eeg: Whether EEG data is present
            has_text: Whether text data is present
            run_simulation: Whether to run neural simulations
            data: Original request data
            
        Returns:
            List of pipeline steps (Celery tasks)
        """
        pipeline_steps = []
        
        # Group preprocessing steps that can run in parallel
        preprocessing_tasks = []
        processing_results = {}
        
        # Preprocessing step - applied to all data before specialized processing
        # This step uses the integrated preprocessing pipeline
        pipeline_steps.append(self.agent_registry['preprocessing'].run_pipeline.s(
            data=data,
            pipeline_config=self.preprocessing_pipeline.steps
        ))
        
        # MRI processing
        if has_mri:
            mri_pipeline = self._create_mri_pipeline(data)
            preprocessing_tasks.append(mri_pipeline)
            processing_results['mri_results'] = None  # Placeholder for results
        
        # EEG processing
        if has_eeg:
            eeg_pipeline = self._create_eeg_pipeline(data)
            preprocessing_tasks.append(eeg_pipeline)
            processing_results['eeg_results'] = None  # Placeholder for results
        
        # Text processing
        if has_text:
            text_pipeline = self._create_text_pipeline(data)
            preprocessing_tasks.append(text_pipeline)
            processing_results['diagnostic_results'] = None  # Placeholder for results
        
        # Add parallel processing step if we have multiple data types
        if len(preprocessing_tasks) > 1:
            pipeline_steps.append(group(*preprocessing_tasks))
        elif preprocessing_tasks:
            pipeline_steps.append(preprocessing_tasks[0])
        
        # Simulation step if requested (requires MRI, optionally uses EEG)
        if run_simulation and has_mri:
            pipeline_steps.append(self.agent_registry['simulation'].process.s())
        
        # Integration step - combines results from different agents
        pipeline_steps.append(self.agent_registry['diagnostic'].integrate_results.s(
            processing_results=processing_results
        ))
        
        # Report generation is always the final step
        pipeline_steps.append(self.agent_registry['report'].generate_report.s())
        
        return pipeline_steps
    
    def _create_mri_pipeline(self, data: Dict[str, Any]):
        """
        Create MRI processing pipeline with preprocessing and analysis.
        
        Args:
            data: Original request data
            
        Returns:
            Celery chain for MRI processing
        """
        mri_files = [item for item in data['files'] if item['type'] == FileType.MRI.value]
        
        # MRI processing doesn't need separate preprocessing now
        # as it's handled by the integrated preprocessing pipeline
        return self.agent_registry['imaging'].process.s(mri_files)
    
    def _create_eeg_pipeline(self, data: Dict[str, Any]):
        """
        Create EEG processing pipeline.
        
        Args:
            data: Original request data
            
        Returns:
            Celery chain for EEG processing
        """
        eeg_files = [item for item in data['files'] if item['type'] == FileType.EEG.value]
        
        # EEG processing doesn't need separate preprocessing now
        # as it's handled by the integrated preprocessing pipeline
        return self.agent_registry['eeg'].process.s(eeg_files)
    
    def _create_text_pipeline(self, data: Dict[str, Any]):
        """
        Create text processing pipeline.
        
        Args:
            data: Original request data
            
        Returns:
            Celery chain for text processing
        """
        text_files = [item for item in data['files'] if item['type'] == FileType.TEXT.value]
        
        # Text processing doesn't need separate preprocessing now
        # as it's handled by the integrated preprocessing pipeline
        return self.agent_registry['diagnostic'].process.s(text_files)