# agents/report/agent.py
from typing import Dict, Any, List, Optional
import os
from datetime import datetime
import numpy as np
from ..base_agent import BaseAgent
from .generator import ReportGenerator
from database.repositories.study_repository import StudyRepository
from database.repositories.patient_repository import PatientRepository
from backend.services.orchestrator import OrchestrationService
from backend.services.storage import StorageService

class ReportAgent(BaseAgent):
    """Agent responsible for generating comprehensive medical reports
    based on data from other specialized agents. Integrates with database
    to validate inputs and store reports."""
    
    def __init__(self, config: Dict[str, Any], orchestration_service: Optional[OrchestrationService] = None):
        super().__init__(name="report_agent", config=config)
        self.report_generator = ReportGenerator(
            templates_dir=os.path.join(os.path.dirname(__file__), "templates")
        )
        self.orchestration_service = orchestration_service or OrchestrationService()
        self.storage_service = StorageService()
        self.logger.info("Report agent initialized with database integration")
    
    def load_model(self):
        """Load the model from the specified path - reports don't need model loading."""
        self.logger.info("Report agent doesn't require model loading")
        # Report generation doesn't require model loading
        pass
        
    async def process(self, request: Dict[str, Any], study_repo: StudyRepository, patient_repo: PatientRepository) -> Dict[str, Any]:
        """Process a request to generate a report.
        
        Args:
            request: Dictionary containing report request data
                - case_id: Study ID (UUID)
                - patient_info: Dictionary with patient details (patient_id)
                - diagnostic_results: Optional diagnostic data
                - imaging_results: MRI results (fetched from S3 if not provided)
                - eeg_results: EEG results (fetched from S3 if not provided)
                - simulation_results: Optional simulation data
                - report_type: Type of report (e.g., 'comprehensive')
            study_repo: StudyRepository for database access
            patient_repo: PatientRepository for patient validation
        
        Returns:
            Dictionary with report status, data, and metadata
        """
        case_id = request.get('case_id')
        self.logger.info(f"Generating report for case ID: {case_id}")
        
        try:
            # Validate patient_info
            patient_info = request.get('patient_info', {})
            patient_id = patient_info.get('patient_id')
            if not patient_id:
                study = await study_repo.get_by_id(case_id)
                patient_info['patient_id'] = study.patient_id
            
            # Fetch agent results from S3 if not provided
            diagnostic_data = request.get('diagnostic_results', {})
            simulation_data = request.get('simulation_results', {})
            
            imaging_data = request.get('imaging_results', {})
            if not imaging_data:
                imaging_files = await study_repo.get_file_info_by_study(case_id, file_type='mri_result')
                if imaging_files:
                    latest_file = max(imaging_files, key=lambda x: x.get('created_at', datetime.min))
                    imaging_data = await self.storage_service.get_file_from_s3(latest_file['filepath'], as_json=True)
                    self.logger.info(f"Fetched imaging results from S3 for study {case_id}")
            
            eeg_data = request.get('eeg_results', {})
            if not eeg_data:
                eeg_files = await study_repo.get_file_info_by_study(case_id, file_type='eeg_result')
                if eeg_files:
                    latest_file = max(eeg_files, key=lambda x: x.get('created_at', datetime.min))
                    eeg_data = await self.storage_service.get_file_from_s3(latest_file['filepath'], as_json=True)
                    self.logger.info(f"Fetched EEG results from S3 for study {case_id}")
            
            # Generate the report
            report_data = await self.report_generator.generate(
                case_id=case_id,
                patient_info=patient_info,
                diagnostic_data=diagnostic_data,
                imaging_data=imaging_data,
                eeg_data=eeg_data,
                simulation_data=simulation_data,
                report_type=request.get('report_type', 'comprehensive')
            )
            
            self.logger.info(f"Report generated successfully for case ID: {case_id}")
            return {
                "status": "success",
                "report": report_data,
                "report_id": str(np.random.uuid4())
            }
        
        except Exception as e:
            self.logger.error(f"Error generating report for case ID {case_id}: {str(e)}")
            return {
                "status": "error",
                "error": f"Report generation failed: {str(e)}"
            }