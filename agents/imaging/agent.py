# /agents/imaging/agent.py
from ..base_agent import BaseAgent
from .segmentation import MRISegmentation
from .visualization import Visualization3D
import numpy as np
import logging
import json
from datetime import datetime
from database.repositories.study_repository import StudyRepository
from database.repositories.patient_repository import PatientRepository
from backend.services.orchestrator import OrchestrationService
from backend.services.storage import StorageService
from sqlalchemy.exc import SQLAlchemyError

# Import MRI preprocessing modules
from preprocessing.mri import load_nifti, load_dicom_to_nifti, skull_strip, normalize_intensity

logger = logging.getLogger(__name__)

class ImagingAgent(BaseAgent):
    """
    Agent responsible for processing and analyzing medical imaging data, 
    particularly MRI scans for neurological assessment. Integrates with database
    to validate metadata and store results.
    """
    
    def __init__(self, config=None, orchestration_service: OrchestrationService = None):
        super().__init__(name="imaging_agent", config=config)
        self.segmentation = MRISegmentation()
        self.visualization = Visualization3D()
        self.orchestration_service = orchestration_service or OrchestrationService()
        self.storage_service = StorageService()
        logger.info("Imaging Agent initialized with database integration")
    
    def load_model(self):
        """Load the model from the specified path - implemented by segmentation module."""
        logger.info("Model loading handled by MRISegmentation module")
        # Model loading is handled by the segmentation module
        pass
        
    async def process(self, data, study_repo: StudyRepository, patient_repo: PatientRepository, context=None):
        """
        Process imaging data to extract relevant features and generate visualizations.
        
        Args:
            data (dict): Contains imaging data and processing parameters
                - 'scan_uid': str, UUID of the MRI scan (replaces mri_file_path/dicom_dir)
                - 'mri_data': dict or np.ndarray, pre-loaded MRI data
                - 'patient_id': str, identifier for the patient
                - 'modality': str, type of imaging (e.g., 'T1', 'T2', 'FLAIR')
                - 'task': str, specific analysis task ('segment', 'visualize', or 'analyze')
                - 'preprocessing': dict, preprocessing parameters
                    - 'skip_preprocessing': bool, whether to skip preprocessing
                    - 'skull_strip': bool or dict, skull stripping parameters
                    - 'normalization': bool or dict, normalization parameters
            study_repo: StudyRepository for database access
            patient_repo: PatientRepository for patient validation
            context (dict, optional): Additional context for processing
        
        Returns:
            dict: Results of the imaging analysis
        """
        scan_uid = data.get('scan_uid')
        self.logger.info(f"Processing MRI data for scan {scan_uid or 'unknown'}")
        
        # Initialize results dictionary
        results = {"preprocessing": {}}
        
        try:
            # Validate scan_uid
            if not scan_uid:
                raise ValueError("scan_uid is required")
                
            file_data = await study_repo.get_file_info(scan_uid)
            if not file_data or file_data['file_type'] != 'mri':
                raise ValueError(f"MRI scan with ID {scan_uid} not found")
            
            # Get MriScan metadata
            mri_result = await study_repo.db.execute(
                study_repo.db.query(study_repo.MriScan).filter(study_repo.MriScan.scan_uid == scan_uid)
            )
            mri_scan = mri_result.scalars().first()
            if not mri_scan:
                raise ValueError(f"MRI scan metadata not found for ID {scan_uid}")
                
            # Set modality from MriScan if not provided
            modality = data.get('modality', mri_scan.sequences[0].sequence_type.value if mri_scan.sequences else 'T1')
            data['modality'] = modality
            
            # === PREPROCESSING PHASE ===
            mri_data_dict = None
            
            if 'mri_data' in data and isinstance(data['mri_data'], dict):
                mri_data_dict = data['mri_data']
                self.logger.info("Using pre-loaded MRI data")
                results['preprocessing']['loading'] = "Used pre-loaded data"
                
            elif 'mri_data' in data and isinstance(data['mri_data'], np.ndarray):
                mri_data_dict = {
                    'data': data['mri_data'],
                    'metadata': {
                        'shape': data['mri_data'].shape,
                        'dimensions': len(data['mri_data'].shape),
                        'data_type': str(data['mri_data'].dtype)
                    }
                }
                self.logger.info("Converted numpy array to MRI data dictionary")
                results['preprocessing']['loading'] = "Converted from numpy array"
                
            else:
                try:
                    file_content = await self.storage_service.get_file_from_s3(file_data['filepath'])
                    mri_data_dict = load_nifti(file_content, from_bytes=True)
                    self.logger.info(f"Loaded MRI data from S3 for scan {scan_uid}")
                    results['preprocessing']['loading'] = f"Loaded from S3: {file_data['filepath']}"
                except Exception as e:
                    self.logger.error(f"Failed to load MRI file from S3: {str(e)}")
                    return {"error": f"Failed to load MRI file: {str(e)}"}
            
            # Apply preprocessing if not disabled
            preprocessing_config = data.get('preprocessing', {})
            if not preprocessing_config.get('skip_preprocessing', False):
                if preprocessing_config.get('skull_strip', True):
                    skull_strip_params = preprocessing_config.get('skull_strip', {})
                    if isinstance(skull_strip_params, bool):
                        skull_strip_params = {}
                    
                    try:
                        mri_data_dict = skull_strip(
                            mri_data_dict,
                            method=skull_strip_params.get('method', 'bet'),
                            intensity_threshold=skull_strip_params.get('intensity_threshold', 0.1),
                            remove_small_objects=skull_strip_params.get('remove_small_objects', True),
                            largest_component_only=skull_strip_params.get('largest_component_only', True)
                        )
                        self.logger.info("Applied skull stripping")
                        results['preprocessing']['skull_stripping'] = "Applied"
                    except Exception as e:
                        self.logger.error(f"Skull stripping failed: {str(e)}")
                        results['preprocessing']['skull_stripping'] = f"Failed: {str(e)}"
                
                if preprocessing_config.get('normalization', True):
                    norm_params = preprocessing_config.get('normalization', {})
                    if isinstance(norm_params, bool):
                        norm_params = {}
                    
                    try:
                        mri_data_dict = normalize_intensity(
                            mri_data_dict,
                            method=norm_params.get('method', 'z-score'),
                            percentiles=norm_params.get('percentiles', (1.0, 99.0))
                        )
                        self.logger.info(f"Applied intensity normalization using {norm_params.get('method', 'z-score')} method")
                        results['preprocessing']['normalization'] = f"Applied {norm_params.get('method', 'z-score')}"
                    except Exception as e:
                        self.logger.error(f"Intensity normalization failed: {str(e)}")
                        results['preprocessing']['normalization'] = f"Failed: {str(e)}"
            
            mri_data = mri_data_dict['data']
            results['preprocessing']['metadata'] = mri_data_dict.get('metadata', {})
            
            # === EXISTING PROCESSING LOGIC ===
            task = data.get('task', 'analyze')
            
            if task == 'segment' or task == 'analyze':
                segmentation_results = self.segmentation.segment(
                    mri_data, 
                    modality=modality,
                    regions=data.get('regions', ['hippocampus', 'cortex', 'ventricles'])
                )
                results['segmentation'] = segmentation_results
                results['volumes'] = self._calculate_volumes(segmentation_results)
                
                if task == 'analyze':
                    results['abnormalities'] = self._detect_abnormalities(mri_data, segmentation_results)
            
            if task == 'visualize' or task == 'analyze':
                if task == 'analyze' and 'segmentation' in results:
                    segmentation_data = results['segmentation']
                else:
                    segmentation_data = self.segmentation.segment(
                        mri_data,
                        modality=modality,
                        regions=data.get('regions', ['hippocampus', 'cortex', 'ventricles'])
                    )
                
                visualization = self.visualization.generate(
                    mri_data,
                    segmentation=segmentation_data,
                    type=data.get('visualization_type', '3d_render')
                )
                results['visualization'] = visualization
            
            # Add metadata
            study = await study_repo.get_by_id(data.get('study_id'))
            results['metadata'] = {
                'scan_uid': scan_uid,
                'modality': modality,
                'acquisition_date': study.acquisition_date.isoformat() if study.acquisition_date else None,
                'processing_date': self._get_current_datetime()
            }
            
            self.logger.info(f"Completed MRI analysis for scan {scan_uid}")
            return results
        
        except Exception as e:
            self.logger.error(f"Error processing MRI data: {str(e)}")
            return {"error": f"Processing failed: {str(e)}"}
    
    def _calculate_volumes(self, segmentation):
        """Calculate volumes of different brain regions from segmentation"""
        volumes = {}
        for region, mask in segmentation.items():
            # Volume is calculated as the sum of voxels times voxel dimensions
            # Assuming isotropic voxels of 1mm³ for simplicity
            volumes[region] = np.sum(mask) * 1.0  # in mm³
        
        return volumes
    
    def _detect_abnormalities(self, mri_data, segmentation):
        """Detect structural abnormalities based on segmentation and intensity values"""
        abnormalities = {}
        
        # Simple abnormality detection based on size and shape
        for region, mask in segmentation.items():
            if region == 'ventricles':
                # Check for ventricular enlargement
                volume = np.sum(mask) * 1.0  # in mm³
                if volume > 40000:  # Threshold for enlarged ventricles
                    abnormalities['enlarged_ventricles'] = {
                        'confidence': 0.85,
                        'volume': volume,
                        'region': 'ventricles'
                    }
            
            elif region == 'hippocampus':
                # Check for hippocampal atrophy
                volume = np.sum(mask) * 1.0  # in mm³
                if volume < 3000:  # Threshold for hippocampal atrophy
                    abnormalities['hippocampal_atrophy'] = {
                        'confidence': 0.75,
                        'volume': volume,
                        'region': 'hippocampus'
                    }
                    
        # Check for intensity abnormalities
        masked_data = mri_data * segmentation.get('cortex', np.zeros_like(mri_data))
        if np.percentile(masked_data[masked_data > 0], 95) > 0.8:
            abnormalities['cortical_hyperintensity'] = {
                'confidence': 0.65,
                'region': 'cortex',
                'mean_intensity': float(np.mean(masked_data[masked_data > 0]))
            }
            
        return abnormalities
    
    def _get_current_datetime(self):
        """Get current date and time in ISO format"""
        return datetime.now().isoformat()