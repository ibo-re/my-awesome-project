"""
Diagnostic agent implementation for medical diagnostics.
This agent analyzes medical data and provides diagnostic insights with text preprocessing.
"""

import logging
from typing import Dict, List, Any, Optional
import numpy as np

from ..base_agent import BaseAgent
from .inference import DiagnosticInferenceEngine
from .prompts import DIAGNOSTIC_PROMPTS
from preprocessing.text import TextPreprocessor, Tokenizer

# Import database repositories
from database.repositories.patient_repository import PatientRepository
from database.repositories.study_repository import StudyRepository
from database.repositories.report_repository import ReportRepository

logger = logging.getLogger(__name__)

class DiagnosticAgent(BaseAgent):
    """
    Agent responsible for running diagnostic analyses on patient data
    using biomedical language models and structured reasoning with text preprocessing.
    """
    
    def __init__(self, 
                model_path: str = "models/biogpt/latest", 
                confidence_threshold: float = 0.75,
                max_alternatives: int = 3,
                preprocess_text: bool = True,
                db_session=None,
                **kwargs):
        """
        Initialize the diagnostic agent.
        
        Args:
            model_path: Path to the BioGPT model weights
            confidence_threshold: Minimum confidence score to include a diagnosis
            max_alternatives: Maximum number of alternative diagnoses to suggest
            preprocess_text: Whether to preprocess text inputs
            db_session: Database session for repository access
            **kwargs: Additional arguments passed to the base agent
        """
        super().__init__(**kwargs)
        self.inference_engine = DiagnosticInferenceEngine(model_path=model_path)
        self.confidence_threshold = confidence_threshold
        self.max_alternatives = max_alternatives
        self.preprocess_text = preprocess_text
        
        # Initialize database repositories
        self.db_session = db_session
        if db_session:
            self.patient_repo = PatientRepository(db_session)
            self.study_repo = StudyRepository(db_session)
            self.report_repo = ReportRepository(db_session)
            logger.info("Database repositories initialized for DiagnosticAgent")
        else:
            self.patient_repo = None
            self.study_repo = None
            self.report_repo = None
            logger.warning("No database session provided - repositories not initialized")
        
        # Initialize text preprocessing components
        if self.preprocess_text:
            self.text_preprocessor = TextPreprocessor(
                lowercase=True,
                normalize_unicode=True,
                remove_html=True,
                remove_urls=True,
                remove_email=True,
                remove_numbers=False  # Keep numbers for medical data
            )
            
            self.tokenizer = Tokenizer(
                lowercase=True,
                remove_punctuation=True
            )
            
        logger.info(f"Initialized DiagnosticAgent with model: {model_path}")
        
    async def process_request(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a diagnostic request and generate insights.
        
        Args:
            request_data: Dict containing patient data, symptoms, medical history, etc.
            
        Returns:
            Dict containing diagnostic results, confidence scores, and recommendations
        """
        logger.debug(f"Processing diagnostic request: {request_data.get('request_id', 'unknown')}")
        
        try:
            # Check if patient_id or study_id is provided but not patient_data
            patient_id = request_data.get("patient_id")
            study_id = request_data.get("study_id")
            
            # Fetch patient data from database if needed
            patient_data = request_data.get("patient_data", {})
            if not patient_data and patient_id and self.patient_repo:
                try:
                    patient = await self.patient_repo.get_by_id(patient_id)
                    if patient:
                        patient_data = {
                            "id": patient.id,
                            "name": patient.name,
                            "age": patient.age,
                            "gender": patient.gender,
                            "medical_history": patient.medical_history,
                            "allergies": patient.allergies
                        }
                        logger.info(f"Fetched patient data for ID: {patient_id}")
                except Exception as e:
                    logger.error(f"Error fetching patient data: {str(e)}")
            
            # Fetch study data from database if needed
            study_data = request_data.get("study_data", {})
            if not study_data and study_id and self.study_repo:
                try:
                    study = await self.study_repo.get_by_id(study_id)
                    if study:
                        study_data = {
                            "id": study.id,
                            "date": study.date,
                            "type": study.type,
                            "description": study.description,
                            "status": study.status
                        }
                        
                        # If patient_id not provided but available from study
                        if not patient_id and not patient_data and study.patient_id:
                            patient = await self.patient_repo.get_by_id(study.patient_id)
                            if patient:
                                patient_data = {
                                    "id": patient.id,
                                    "name": patient.name,
                                    "age": patient.age,
                                    "gender": patient.gender,
                                    "medical_history": patient.medical_history,
                                    "allergies": patient.allergies
                                }
                        
                        # Fetch related scan data
                        scans = []
                        for scan in study.scans:
                            scan_type = scan.__class__.__name__.lower()
                            scan_data = {
                                "id": scan.id,
                                "type": scan_type,
                                "date": scan.date,
                                "file_path": scan.file_path
                            }
                            
                            # Add type-specific fields
                            if scan_type == "mri":
                                scan_data.update({
                                    "scan_type": scan.scan_type,
                                    "metadata": scan.metadata
                                })
                            elif scan_type == "eeg":
                                scan_data.update({
                                    "duration": scan.duration,
                                    "channels": scan.channels
                                })
                                
                            scans.append(scan_data)
                            
                        study_data["scans"] = scans
                        logger.info(f"Fetched study data for ID: {study_id}")
                except Exception as e:
                    logger.error(f"Error fetching study data: {str(e)}")
            
            # Extract relevant data
            symptoms = request_data.get("symptoms", [])
            medical_history = request_data.get("medical_history", [])
            
            # Add medical history from patient data if not provided directly
            if not medical_history and "medical_history" in patient_data:
                if isinstance(patient_data["medical_history"], list):
                    medical_history = patient_data["medical_history"]
                elif isinstance(patient_data["medical_history"], str):
                    medical_history = [patient_data["medical_history"]]
            
            lab_results = request_data.get("lab_results", {})
            
            # Preprocess text inputs if enabled
            if self.preprocess_text:
                symptoms = self._preprocess_text_list(symptoms)
                medical_history = self._preprocess_text_list(medical_history)
                
                # Process any text fields in lab results descriptions
                if lab_results and isinstance(lab_results, dict):
                    for key, value in lab_results.items():
                        if isinstance(value, str) and not value.replace('.', '', 1).isdigit():
                            lab_results[key] = self.text_preprocessor.preprocess(value)
            
            # Validate request
            if not symptoms and not lab_results:
                return {
                    "status": "error",
                    "message": "Insufficient data for diagnosis. Please provide symptoms or lab results."
                }
            
            # Generate diagnostic prompt
            prompt = self._generate_diagnostic_prompt(
                patient_data=patient_data,
                symptoms=symptoms,
                medical_history=medical_history,
                lab_results=lab_results
            )
            
            # Run inference
            inference_results = await self.inference_engine.run_inference(
                prompt=prompt,
                temperature=0.3,
                max_tokens=1024
            )
            
            # Process and structure results
            processed_results = self._process_inference_results(inference_results)
            
            # Add confidence metrics
            result_with_confidence = self._add_confidence_metrics(processed_results)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(result_with_confidence, patient_data)
            
            # Compile final response
            response = {
                "status": "success",
                "request_id": request_data.get("request_id"),
                "diagnoses": result_with_confidence["diagnoses"],
                "differential_diagnoses": result_with_confidence["differential_diagnoses"],
                "confidence": result_with_confidence["confidence"],
                "recommendations": recommendations,
                "follow_up_tests": result_with_confidence.get("follow_up_tests", []),
                "text_preprocessed": self.preprocess_text
            }
            
            # If database access is available, save diagnostic report
            if self.report_repo and (patient_id or patient_data.get("id")):
                try:
                    report_data = {
                        "patient_id": patient_id or patient_data.get("id"),
                        "study_id": study_id,
                        "report_type": "diagnostic",
                        "title": f"Diagnostic Report - {patient_data.get('name', 'Unknown')}",
                        "content": processed_results.get("raw_output", ""),
                        "diagnoses": [d["name"] for d in response["diagnoses"]],
                        "differential_diagnoses": [d["name"] for d in response["differential_diagnoses"]],
                        "confidence_score": response["confidence"]["overall"],
                        "report_date": None  # Will be set to current date by repository
                    }
                    
                    report_id = await self.report_repo.create(report_data)
                    response["report_id"] = report_id
                    logger.info(f"Saved diagnostic report with ID: {report_id}")
                except Exception as e:
                    logger.error(f"Error saving diagnostic report: {str(e)}")
                    response["report_saved"] = False
            
            logger.info(f"Completed diagnostic analysis for request: {request_data.get('request_id', 'unknown')}")
            return response
            
        except Exception as e:
            logger.error(f"Error processing diagnostic request: {str(e)}", exc_info=True)
            return {
                "status": "error",
                "message": f"Diagnostic processing failed: {str(e)}",
                "request_id": request_data.get("request_id")
            }
    
    async def get_patient_history(self, patient_id: int) -> Dict[str, Any]:
        """
        Retrieve complete patient history from the database.
        
        Args:
            patient_id: ID of the patient
            
        Returns:
            Dictionary containing patient history data
        """
        if not self.patient_repo or not self.study_repo or not self.report_repo:
            logger.error("Database repositories not initialized")
            return {"error": "Database not available"}
            
        try:
            patient = await self.patient_repo.get_by_id(patient_id)
            if not patient:
                return {"error": "Patient not found"}
                
            # Get studies
            studies = await self.study_repo.get_by_patient_id(patient_id)
            
            # Get reports
            reports = await self.report_repo.get_by_patient_id(patient_id)
            
            return {
                "patient": {
                    "id": patient.id,
                    "name": patient.name,
                    "age": patient.age,
                    "gender": patient.gender,
                    "medical_history": patient.medical_history,
                    "allergies": patient.allergies
                },
                "studies": [
                    {
                        "id": study.id,
                        "date": study.date,
                        "type": study.type,
                        "description": study.description,
                        "status": study.status
                    } for study in studies
                ],
                "reports": [
                    {
                        "id": report.id,
                        "report_type": report.report_type,
                        "title": report.title,
                        "report_date": report.report_date,
                        "diagnoses": report.diagnoses
                    } for report in reports
                ]
            }
        except Exception as e:
            logger.error(f"Error retrieving patient history: {str(e)}")
            return {"error": f"Failed to retrieve patient history: {str(e)}"}
    
    async def save_diagnostic_report(self, report_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Save a diagnostic report to the database.
        
        Args:
            report_data: Report information to save
            
        Returns:
            Status of the save operation
        """
        if not self.report_repo:
            logger.error("Report repository not initialized")
            return {"error": "Database not available"}
            
        try:
            # Ensure required fields
            required_fields = ["patient_id", "diagnoses", "content"]
            for field in required_fields:
                if field not in report_data:
                    return {"error": f"Missing required field: {field}"}
            
            # Add report type if not specified
            if "report_type" not in report_data:
                report_data["report_type"] = "diagnostic"
                
            report_id = await self.report_repo.create(report_data)
            return {
                "status": "success",
                "report_id": report_id,
                "message": "Report saved successfully"
            }
        except Exception as e:
            logger.error(f"Error saving report: {str(e)}")
            return {"error": f"Failed to save report: {str(e)}"}
    
    def _preprocess_text_list(self, text_list: List[str]) -> List[str]:
        """
        Preprocess a list of text items.
        
        Args:
            text_list: List of text strings to preprocess
            
        Returns:
            List of preprocessed text strings
        """
        if not self.preprocess_text or not text_list:
            return text_list
            
        return self.text_preprocessor.batch_preprocess(text_list)
    
    def _extract_key_terms(self, text: str, min_length: int = 3) -> List[str]:
        """
        Extract key terms from a text using tokenization.
        
        Args:
            text: Text to analyze
            min_length: Minimum token length to include
            
        Returns:
            List of key terms
        """
        if not self.preprocess_text or not text:
            return []
            
        # Use the tokenizer to extract meaningful terms
        tokens = self.tokenizer.tokenize(
            text=text,
            min_length=min_length,
            lemmatize=True  # Use lemmatization for medical terms
        )
        
        # Return unique tokens
        return list(set(tokens))
    
    def _generate_diagnostic_prompt(self, patient_data: Dict, symptoms: List[str], 
                                   medical_history: List[str], lab_results: Dict) -> str:
        """
        Generate a structured prompt for the diagnostic model.
        
        Args:
            patient_data: Patient demographic and basic information
            symptoms: List of reported symptoms
            medical_history: List of relevant medical history events
            lab_results: Dictionary of lab test results
            
        Returns:
            Formatted prompt string for the inference engine
        """
        # Get the base prompt template
        prompt_template = DIAGNOSTIC_PROMPTS["primary_diagnostic"]
        
        # Format patient information
        age = patient_data.get("age", "unknown")
        gender = patient_data.get("gender", "unknown")
        patient_info = f"{age} year old {gender}"
        
        # Format symptoms
        symptoms_text = "\n- " + "\n- ".join(symptoms) if symptoms else "None reported"
        
        # Format medical history
        history_text = "\n- " + "\n- ".join(medical_history) if medical_history else "None reported"
        
        # Format lab results
        lab_text = ""
        if lab_results:
            lab_text = "\n"
            for test, value in lab_results.items():
                reference = lab_results.get(f"{test}_reference", "")
                ref_text = f" (reference range: {reference})" if reference else ""
                lab_text += f"- {test}: {value}{ref_text}\n"
        else:
            lab_text = "None available"
        
        # Extract key terms if preprocessing is enabled
        key_terms = []
        if self.preprocess_text:
            # Extract key terms from symptoms and medical history
            all_text = " ".join(symptoms + medical_history)
            key_terms = self._extract_key_terms(all_text)
            
        # Add key terms section if available
        key_terms_text = ""
        if key_terms:
            key_terms_text = "\nKEY TERMS:\n- " + "\n- ".join(key_terms)
        
        # Assemble the final prompt
        prompt = prompt_template.format(
            patient_info=patient_info,
            symptoms=symptoms_text,
            medical_history=history_text,
            lab_results=lab_text
        )
        
        # Add key terms if available
        if key_terms_text:
            prompt += key_terms_text
        
        return prompt
    
    def _process_inference_results(self, inference_results: Dict) -> Dict:
        """
        Process and structure the raw inference results.
        
        Args:
            inference_results: Raw output from the inference engine
            
        Returns:
            Structured diagnostic results
        """
        # Extract the generated text
        generated_text = inference_results.get("generated_text", "")
        
        # Optionally clean the inference output text
        if self.preprocess_text:
            # Use a custom pattern to clean the output while preserving structure
            custom_patterns = {
                r'\s{2,}': ' ',  # Replace multiple spaces with single space
                r'^\s+|\s+$': ''  # Trim whitespace at start/end of lines
            }
            generated_text = self.text_preprocessor.preprocess(
                generated_text,
                custom_patterns=custom_patterns
            )
        
        # Parse the structured output
        sections = self._parse_sections(generated_text)
        
        # Extract primary diagnoses
        primary_diagnoses = self._extract_diagnoses(sections.get("PRIMARY DIAGNOSIS", ""))
        
        # Extract differential diagnoses
        differential_diagnoses = self._extract_diagnoses(sections.get("DIFFERENTIAL DIAGNOSIS", ""))
        
        # Extract recommended tests
        follow_up_tests = self._extract_list_items(sections.get("RECOMMENDED TESTS", ""))
        
        return {
            "diagnoses": primary_diagnoses,
            "differential_diagnoses": differential_diagnoses,
            "follow_up_tests": follow_up_tests,
            "raw_output": generated_text
        }
    
    def _parse_sections(self, text: str) -> Dict[str, str]:
        """Parse the generated text into sections."""
        sections = {}
        current_section = None
        section_content = []
        
        for line in text.split('\n'):
            # Check if this is a section header
            if line.isupper() and line.endswith(':'):
                # Save the previous section if it exists
                if current_section:
                    sections[current_section] = '\n'.join(section_content)
                
                # Start a new section
                current_section = line.rstrip(':')
                section_content = []
            else:
                # Add to the current section if we have one
                if current_section:
                    section_content.append(line)
        
        # Save the last section
        if current_section:
            sections[current_section] = '\n'.join(section_content)
        
        return sections
    
    def _extract_diagnoses(self, text: str) -> List[Dict]:
        """Extract diagnoses with confidence scores."""
        diagnoses = []
        lines = text.strip().split('\n')
        
        for line in lines:
            if not line.strip():
                continue
                
            # Try to parse "Diagnosis (confidence%)" format
            parts = line.split('(')
            diagnosis_name = parts[0].strip()
            
            # If preprocessing is enabled, clean the diagnosis name
            if self.preprocess_text:
                diagnosis_name = self.text_preprocessor.preprocess(diagnosis_name)
            
            # Extract confidence if available
            confidence = 0.0
            if len(parts) > 1 and ')' in parts[1]:
                try:
                    confidence_text = parts[1].split(')')[0].replace('%', '')
                    confidence = float(confidence_text) / 100
                except ValueError:
                    confidence = 0.0
            
            # Only include diagnoses that meet the confidence threshold
            if confidence >= self.confidence_threshold or not confidence:
                diagnoses.append({
                    "name": diagnosis_name,
                    "confidence": confidence,
                    "icd_code": self._lookup_icd_code(diagnosis_name)
                })
        
        # Sort by confidence and limit to max alternatives
        diagnoses.sort(key=lambda x: x.get("confidence", 0), reverse=True)
        return diagnoses[:self.max_alternatives]
    
    def _extract_list_items(self, text: str) -> List[str]:
        """Extract list items from text."""
        items = []
        for line in text.strip().split('\n'):
            # Look for list items (starting with - or * or number.)
            line = line.strip()
            if line.startswith('-') or line.startswith('*'):
                item = line[1:].strip()
                if self.preprocess_text:
                    item = self.text_preprocessor.preprocess(item)
                items.append(item)
            elif line and line[0].isdigit() and '. ' in line:
                item = line.split('. ', 1)[1].strip()
                if self.preprocess_text:
                    item = self.text_preprocessor.preprocess(item)
                items.append(item)
        return items
    
    def _lookup_icd_code(self, diagnosis: str) -> str:
        """
        Look up the ICD-10 code for a given diagnosis.
        
        In a real implementation, this would query a medical ontology database.
        For now, we return a placeholder.
        """
        # Placeholder - in production this would use a medical terminology service
        return "R69"  # Illness, unspecified
    
    def _add_confidence_metrics(self, results: Dict) -> Dict:
        """
        Add overall confidence metrics to the diagnostic results.
        
        Args:
            results: Processed diagnostic results
            
        Returns:
            Results with added confidence metrics
        """
        # Calculate overall confidence based on primary diagnosis confidence
        diagnoses = results.get("diagnoses", [])
        
        if diagnoses:
            # Use the confidence of the top diagnosis
            top_confidence = diagnoses[0].get("confidence", 0)
            
            # Calculate agreement factor based on differential diagnoses
            differential = results.get("differential_diagnoses", [])
            if differential:
                # If there's a big gap between top diagnosis and alternatives,
                # we have higher confidence
                confidence_gap = top_confidence - differential[0].get("confidence", 0)
                agreement_factor = min(1.0, confidence_gap * 2 + 0.5)
            else:
                agreement_factor = 0.8  # No alternatives suggests moderate confidence
                
            # Calculate overall confidence
            overall_confidence = (top_confidence * 0.7) + (agreement_factor * 0.3)
        else:
            overall_confidence = 0.0
        
        # Add confidence metrics to results
        results["confidence"] = {
            "overall": round(overall_confidence, 2),
            "explanation": self._generate_confidence_explanation(overall_confidence)
        }
        
        return results
    
    def _generate_confidence_explanation(self, confidence: float) -> str:
        """Generate a human-readable explanation of the confidence score."""
        if confidence > 0.9:
            return "High confidence in diagnosis based on clear symptom pattern and supporting evidence."
        elif confidence > 0.75:
            return "Good confidence in diagnosis, though some alternative explanations remain possible."
        elif confidence > 0.5:
            return "Moderate confidence in diagnosis. Additional tests recommended to confirm."
        else:
            return "Low confidence in diagnosis. Insufficient data or atypical presentation."
    
    def _generate_recommendations(self, results: Dict, patient_data: Dict) -> List[Dict]:
        """
        Generate treatment and follow-up recommendations.
        
        Args:
            results: Diagnostic results with confidence
            patient_data: Patient demographic and medical information
            
        Returns:
            List of recommendation objects
        """
        recommendations = []
        
        # Get top diagnosis
        diagnoses = results.get("diagnoses", [])
        if not diagnoses:
            return [{
                "type": "general",
                "text": "Insufficient information for specific recommendations. Consider additional diagnostic tests."
            }]
        
        top_diagnosis = diagnoses[0]["name"]
        confidence = results.get("confidence", {}).get("overall", 0)
        
        # Add diagnosis-specific recommendations
        # In a real system, these would come from clinical guidelines
        if confidence > 0.75:
            recommendations.append({
                "type": "treatment",
                "text": f"Consider standard treatment protocol for {top_diagnosis}."
            })
        else:
            recommendations.append({
                "type": "diagnostic",
                "text": f"Further testing recommended to confirm {top_diagnosis} diagnosis."
            })
        
        # Add follow-up recommendations
        recommendations.append({
            "type": "follow_up",
            "text": "Schedule follow-up appointment in 2 weeks to assess response to treatment."
        })
        
        # Add test recommendations if available
        for test in results.get("follow_up_tests", []):
            recommendations.append({
                "type": "test",
                "text": f"Recommended test: {test}"
            })
        
        return recommendations