# report/generator.py
from typing import Dict, Any, List, Optional
import os
import jinja2
import asyncio
import markdown
import pdfkit
from datetime import datetime

class ReportGenerator:
    """Handles the generation of medical reports based on data from various agents"""
    
    def __init__(self, templates_dir: str):
        """Initialize the report generator with templates directory"""
        self.templates_dir = templates_dir
        self.jinja_env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(templates_dir),
            autoescape=jinja2.select_autoescape(['html', 'xml'])
        )
    
    async def generate(self, 
                      case_id: str,
                      patient_info: Dict[str, Any],
                      diagnostic_data: Dict[str, Any],
                      imaging_data: Dict[str, Any],
                      eeg_data: Dict[str, Any],
                      simulation_data: Dict[str, Any],
                      report_type: str = 'comprehensive') -> Dict[str, Any]:
        """
        Generate a medical report based on the provided data
        
        Args:
            case_id: Unique identifier for the case
            patient_info: Patient demographic and clinical information
            diagnostic_data: Results from the diagnostic agent
            imaging_data: Results from the imaging agent
            eeg_data: Results from the EEG agent
            simulation_data: Results from the simulation agent
            report_type: Type of report to generate (comprehensive, summary, etc.)
            
        Returns:
            Dictionary containing the report data including file paths
        """
        # Select the appropriate template
        template_name = f"{report_type}_report.html"
        template = self.jinja_env.get_template(template_name)
        
        # Prepare data for template
        context = {
            "case_id": case_id,
            "patient_info": patient_info,
            "diagnostic_data": diagnostic_data,
            "imaging_data": imaging_data,
            "eeg_data": eeg_data,
            "simulation_data": simulation_data,
            "timestamp": datetime.now().isoformat(),
            "report_id": f"RPT-{case_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        }
        
        # Generate HTML report
        html_content = template.render(**context)
        
        # Generate markdown version if needed
        markdown_content = None
        if report_type in ["summary", "notes"]:
            # Convert HTML to markdown (simplified)
            # In a real implementation, you'd want a proper HTML to Markdown converter
            markdown_content = self._html_to_markdown(html_content)
        
        # Generate PDF
        pdf_path = os.path.join("/tmp", f"{context['report_id']}.pdf")
        await self._generate_pdf(html_content, pdf_path)
        
        return {
            "report_id": context["report_id"],
            "html_content": html_content,
            "markdown_content": markdown_content,
            "pdf_path": pdf_path,
            "metadata": {
                "case_id": case_id,
                "report_type": report_type,
                "generation_time": context["timestamp"]
            }
        }
    
    def _html_to_markdown(self, html_content: str) -> str:
        """Convert HTML to Markdown - simplified implementation"""
        # In a real application, use a proper HTML to Markdown converter library
        # This is just a placeholder
        return f"# Report\n\n[Generated Markdown content would be here]\n\n"
    
    async def _generate_pdf(self, html_content: str, output_path: str) -> None:
        """Generate a PDF file from HTML content using pdfkit (wkhtmltopdf wrapper)"""
        # Run PDF generation in a separate thread to avoid blocking
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: pdfkit.from_string(
                html_content, 
                output_path,
                options={
                    'page-size': 'Letter',
                    'margin-top': '0.75in',
                    'margin-right': '0.75in',
                    'margin-bottom': '0.75in',
                    'margin-left': '0.75in',
                    'encoding': 'UTF-8',
                    'enable-local-file-access': None,
                }
            )
        )