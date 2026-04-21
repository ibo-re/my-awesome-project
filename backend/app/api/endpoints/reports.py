import logging
from typing import Dict, List, Optional
from uuid import UUID
from datetime import datetime, timedelta

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Query, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import get_current_user, get_db, get_patient_repository, get_study_repository
from app.config import settings
from app.logging import get_request_logger
from database.models.report import ReportStatus, ReportType
from database.repositories.report_repository import ReportRepository
from database.repositories.study_repository import StudyRepository
from database.repositories.patient_repository import PatientRepository
from app.worker import generate_report as generate_report_task
from agents.report.generator import ReportGenerator
from services.orchestrator import OrchestrationService

router = APIRouter()

@router.post("/reports/generate/{job_id}", response_model=Dict)
async def request_report_generation(
        job_id: str,
        background_tasks: BackgroundTasks,
        report_type: str = "standard",
        include_images: bool = True,
        current_user: dict = Depends(get_current_user),
        db=Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Request generation of a report for a completed processing job.
    """
    try:
        # Validate job ID format
        job_uuid = UUID(job_id)
        
        # Initialize repositories and services
        report_repo = ReportRepository(db)
        orchestration_service = OrchestrationService()
        
        # Check if the job exists and is completed
        job_info = orchestration_service.results_cache.get(job_id)
        if not job_info:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Processing job not found"
            )
        
        if job_info["status"] != "completed":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot generate report for incomplete processing job"
            )
        
        # Get file info
        file_info = await study_repo.get_file_info(job_info["upload_id"])
        if not file_info:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"File with ID {job_info['upload_id']} not found"
            )
        
        # Verify patient exists
        patient = await patient_repo.get_by_id(file_info["patient_id"])
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient with ID {file_info['patient_id']} not found"
            )
        
        # Create report entry in database with pending status
        report = await report_repo.create({
            "study_id": file_info["study_id"],
            "report_type": ReportType(report_type.upper()),
            "status": ReportStatus.PENDING,
            "created_by": current_user["id"],
            "ai_analysis": {"include_images": include_images}
        })
        
        # Queue the report generation task using Celery
        task = generate_report_task.delay(
            user_id=current_user["id"],
            result_ids=[job_info["result_id"]],
            report_type=report_type
        )
        
        # Update the report with task ID
        await report_repo.update(report.id, {"task_id": task.id})
        
        logger.info(f"Report generation job queued for job_id {job_id} with type {report_type}")

        return {
            "report_id": str(report.id),
            "job_id": job_id,
            "report_status": "queued",
            "report_type": report_type,
            "include_images": include_images,
            "task_id": task.id
        }

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid job ID format"
        )
    except SQLAlchemyError as e:
        logger.error(f"Database error when requesting report generation: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error requesting report generation for job {job_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to request report generation"
        )

@router.get("/reports/{report_id}", response_model=Dict)
async def get_report(
        report_id: str = Path(..., description="The ID of the report to retrieve"),
        format: str = Query("json", description="Format of the report (json, pdf, or html)"),
        current_user: dict = Depends(get_current_user),
        db=Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Retrieve a generated report in the specified format.
    """
    try:
        # Validate report ID format
        report_uuid = UUID(report_id)
        
        # Initialize repositories
        report_repo = ReportRepository(db)
        
        # Get the report from database
        report = await report_repo.get_report(report_id)
        if not report:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Report not found"
            )
        
        # Check user permission
        if report.created_by != current_user["id"] and not current_user.get("is_admin", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to access this report"
            )
        
        # Verify patient and study
        patient = await patient_repo.get_by_id(report.study.patient_id)
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient with ID {report.study.patient_id} not found"
            )
        
        # Check if report is ready
        if report.status != ReportStatus.COMPLETED:
            return {
                "report_id": str(report.id),
                "status": report.status,
                "message": "Report is still being generated"
            }
        
        # Initialize report generator
        report_generator = ReportGenerator()
        
        # Return the report in the requested format
        if format == "json":
            return {
                "report_id": str(report.id),
                "study_id": report.study_id,
                "generated_at": report.created_at.isoformat(),
                "content": report.content,
                "ai_analysis": report.ai_analysis
            }
        elif format == "pdf":
            try:
                pdf_data = await report_generator.generate_pdf(report)
                return JSONResponse(
                    content={
                        "report_id": str(report.id),
                        "download_url": f"/api/reports/{report_id}/download?format=pdf"
                    },
                    status_code=200
                )
            except Exception as e:
                logger.error(f"Error generating PDF for report {report_id}: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to generate PDF: {str(e)}"
                )
        elif format == "html":
            try:
                html_data = await report_generator.generate_html(report)
                return JSONResponse(
                    content={
                        "report_id": str(report.id),
                        "download_url": f"/api/reports/{report_id}/download?format=html"
                    },
                    status_code=200
                )
            except Exception as e:
                logger.error(f"Error generating HTML for report {report_id}: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to generate HTML: {str(e)}"
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported format. Supported formats: json, pdf, html"
            )

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid report ID format"
        )
    except SQLAlchemyError as e:
        logger.error(f"Database error when retrieving report {report_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error retrieving report {report_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve report"
        )

@router.get("/reports", response_model=List[Dict])
async def list_reports(
        patient_id: Optional[str] = None,
        file_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        current_user: dict = Depends(get_current_user),
        skip: int = 0,
        limit: int = 100,
        db=Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    List all generated reports with optional filtering.
    """
    try:
        # Initialize repositories
        report_repo = ReportRepository(db)
        
        # Validate patient if provided
        if patient_id:
            patient = await patient_repo.get_by_id(patient_id)
            if not patient:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Patient with ID {patient_id} not found"
                )
        
        # Parse date parameters if provided
        from_date = datetime.fromisoformat(date_from) if date_from else None
        to_date = datetime.fromisoformat(date_to) if date_to else None
        
        # Query reports with filters
        filters = {}
        if patient_id:
            filters["patient_id"] = patient_id
        if file_type:
            filters["file_type"] = file_type
        
        reports = await report_repo.list_reports(
            user_id=current_user["id"],
            is_admin=current_user.get("is_admin", False),
            from_date=from_date,
            to_date=to_date,
            filters=filters,
            skip=skip,
            limit=limit
        )
        
        logger.info(f"Listed {len(reports)} reports for user {current_user['id']}")
        
        # Format the reports for the response
        result = []
        for report in reports:
            result.append({
                "report_id": str(report.id),
                "study_id": report.study_id,
                "generated_at": report.created_at.isoformat() if report.created_at else None,
                "status": report.status,
                "report_type": report.report_type
            })
        
        return result
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid date format: {str(e)}"
        )
    except SQLAlchemyError as e:
        logger.error(f"Database error when listing reports: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error listing reports: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list reports"
        )

@router.get("/reports/templates", response_model=List[Dict])
async def list_report_templates(
        file_type: Optional[str] = None,
        current_user: dict = Depends(get_current_user),
        db=Depends(get_db),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    List available report templates.
    """
    try:
        logger.info("Listing available report templates.")
        
        # Initialize repositories
        report_repo = ReportRepository(db)
        
        # Get available templates from database
        templates = await report_repo.get_available_templates(file_type)
        
        result = []
        for template in templates:
            result.append({
                "name": template.name,
                "description": template.description,
                "version": template.version,
                "file_type": template.file_type
            })
        
        return result
        
    except SQLAlchemyError as e:
        logger.error(f"Database error when listing report templates: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error listing report templates: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list report templates"
        )

@router.put("/reports/{report_id}/share", response_model=Dict)
async def share_report(
        report_id: str,
        email: Optional[str] = None,
        generate_link: bool = True,
        expiry_days: int = 7,
        current_user: dict = Depends(get_current_user),
        db=Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Share a report via email or generate a shareable link.
    """
    try:
        # Validate report ID format
        report_uuid = UUID(report_id)
        
        # Initialize repositories
        report_repo = ReportRepository(db)
        
        # Get the report
        report = await report_repo.get_report(report_id)
        if not report:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Report not found"
            )
        
        # Check user permission
        if report.created_by != current_user["id"] and not current_user.get("is_admin", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to share this report"
            )
        
        # Verify patient and study
        patient = await patient_repo.get_by_id(report.study.patient_id)
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient with ID {report.study.patient_id} not found"
            )
        
        # Generate expiry date
        expiry_date = datetime.utcnow() + timedelta(days=expiry_days)
        
        # Create share record in database
        share = await report_repo.create_share(
            report_id=report_id,
            email=email,
            expires_at=expiry_date,
            created_by=current_user["id"]
        )
        
        # Generate a sharing link if requested
        sharing_link = None
        if generate_link:
            sharing_link = f"{settings.API_BASE_URL}/shared/reports/{report_id}?token={share.access_token}"
        
        # Send email if requested
        if email:
            # Here we would call an email service
            logger.info(f"Sending report {report_id} to {email}")
        
        return {
            "report_id": report_id,
            "shared_with": email,
            "sharing_link": sharing_link,
            "expires_at": expiry_date.isoformat()
        }

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid report ID format"
        )
    except SQLAlchemyError as e:
        logger.error(f"Database error when sharing report {report_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error sharing report {report_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to share report"
        )

@router.delete("/reports/{report_id}", response_model=Dict)
async def delete_report(
        report_id: str,
        current_user: dict = Depends(get_current_user),
        db=Depends(get_db),
        patient_repo: PatientRepository = Depends(get_patient_repository),
        study_repo: StudyRepository = Depends(get_study_repository),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Delete a report.
    """
    try:
        # Validate report ID format
        report_uuid = UUID(report_id)
        
        # Initialize repositories
        report_repo = ReportRepository(db)
        
        # Get the report
        report = await report_repo.get_report(report_id)
        if not report:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Report not found"
            )
        
        # Check user permission
        if report.created_by != current_user["id"] and not current_user.get("is_admin", False):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not authorized to delete this report"
            )
        
        # Verify patient and study
        patient = await patient_repo.get_by_id(report.study.patient_id)
        if not patient:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Patient with ID {report.study.patient_id} not found"
            )
        
        # Delete the report
        deleted = await report_repo.delete_report(report_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to delete report"
            )
        
        return {
            "report_id": report_id,
            "status": "deleted",
            "message": "Report deleted successfully"
        }

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid report ID format"
        )
    except SQLAlchemyError as e:
        logger.error(f"Database error when deleting report {report_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error deleting report {report_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete report"
        )

@router.get("/reports/statistics", response_model=Dict)
async def get_reports_statistics(
        time_period: str = "month",
        current_user: dict = Depends(get_current_user),
        db=Depends(get_db),
        logger: logging.Logger = Depends(get_request_logger)
):
    """
    Get statistics about reports generated.
    """
    try:
        logger.info("Fetching reports statistics.")
        
        # Initialize repositories
        report_repo = ReportRepository(db)
        
        # Get date range based on time period
        end_date = datetime.utcnow()
        if time_period == "week":
            start_date = end_date - timedelta(days=7)
        elif time_period == "month":
            start_date = end_date - timedelta(days=30)
        elif time_period == "quarter":
            start_date = end_date - timedelta(days=90)
        elif time_period == "year":
            start_date = end_date - timedelta(days=365)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid time period. Supported values: week, month, quarter, year"
            )
        
        # Get statistics from repository
        stats = await report_repo.get_statistics(
            user_id=current_user["id"],
            is_admin=current_user.get("is_admin", False),
            start_date=start_date,
            end_date=end_date,
            time_period=time_period
        )
        
        return stats
        
    except SQLAlchemyError as e:
        logger.error(f"Database error when fetching report statistics: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error occurred"
        )
    except Exception as e:
        logger.error(f"Error fetching report statistics: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fetch report statistics"
        )