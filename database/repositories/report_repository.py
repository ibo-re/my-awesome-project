# database/repositories/report_repository.py
from typing import Optional, List, Dict, Any, Union, Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import or_, and_, desc, func, select
from fastapi import HTTPException, status
from datetime import datetime, timedelta
from ..models.report import Report, ReportTypeEnum, ReportStatusEnum
from .base import BaseRepository

class ReportRepository(BaseRepository[Report, Any, Any]):
    """
    Repository for Report-related operations
    """
    def __init__(self):
        super().__init__(Report)
    
    async def get_by_uid(self, db: AsyncSession, report_uid: str) -> Optional[Report]:
        """
        Get a report by UID
        """
        result = await db.execute(select(Report).where(Report.report_uid == report_uid))
        return result.scalars().first()
    
    async def get_with_study(self, db: AsyncSession, report_id: int) -> Optional[Report]:
        """
        Get a report with study information
        """
        result = await db.execute(
            select(Report).options(joinedload(Report.study)).where(Report.id == report_id)
        )
        return result.scalars().first()
    
    async def get_with_authors(self, db: AsyncSession, report_id: int) -> Optional[Report]:
        """
        Get a report with author information
        """
        result = await db.execute(
            select(Report).options(
                joinedload(Report.created_by_user),
                joinedload(Report.updated_by_user),
                joinedload(Report.reviewer)
            ).where(Report.id == report_id)
        )
        return result.scalars().first()
    
    async def get_complete_report(self, db: AsyncSession, report_id: int) -> Optional[Report]:
        """
        Get a report with all related information
        """
        result = await db.execute(
            select(Report).options(
                joinedload(Report.study),
                joinedload(Report.created_by_user),
                joinedload(Report.updated_by_user),
                joinedload(Report.reviewer),
                joinedload(Report.previous_version),
                joinedload(Report.next_versions)
            ).where(Report.id == report_id)
        )
        return result.scalars().first()
    
    async def get_study_reports(
        self, 
        db: AsyncSession, 
        study_id: int,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Get all reports for a study
        """
        result = await db.execute(
            select(Report).where(Report.study_id == study_id)
            .order_by(desc(Report.created_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_reports_by_status(
        self,
        db: AsyncSession,
        status: ReportStatusEnum,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Get reports by status
        """
        result = await db.execute(
            select(Report).where(Report.status == status)
            .order_by(desc(Report.updated_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_reports_by_type(
        self,
        db: AsyncSession,
        report_type: ReportTypeEnum,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Get reports by type
        """
        result = await db.execute(
            select(Report).where(Report.report_type == report_type)
            .order_by(desc(Report.updated_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_reports_created_by(
        self,
        db: AsyncSession,
        user_id: int,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Get reports created by a specific user
        """
        result = await db.execute(
            select(Report).where(Report.created_by == user_id)
            .order_by(desc(Report.created_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_reports_updated_by(
        self,
        db: AsyncSession,
        user_id: int,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Get reports updated by a specific user
        """
        result = await db.execute(
            select(Report).where(Report.updated_by == user_id)
            .order_by(desc(Report.updated_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_reports_pending_review(
        self,
        db: AsyncSession,
        reviewer_id: Optional[int] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Get reports pending review, optionally filtered by reviewer
        """
        query = select(Report).where(Report.status == ReportStatusEnum.PENDING_REVIEW)
        
        if reviewer_id:
            query = query.where(Report.reviewer_id == reviewer_id)
            
        result = await db.execute(query.order_by(desc(Report.updated_at)).offset(skip).limit(limit))
        return result.scalars().all()
    
    async def search_reports(
        self,
        db: AsyncSession,
        search_term: str,
        study_id: Optional[int] = None,
        report_type: Optional[ReportTypeEnum] = None,
        status: Optional[ReportStatusEnum] = None,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Search reports based on various criteria
        """
        search_pattern = f"%{search_term}%"
        
        query = select(Report).where(
            or_(
                Report.title.ilike(search_pattern),
                Report.content.ilike(search_pattern),
                Report.impression.ilike(search_pattern),
                Report.report_uid.ilike(search_pattern)
            )
        )
        
        if study_id:
            query = query.where(Report.study_id == study_id)
            
        if report_type:
            query = query.where(Report.report_type == report_type)
            
        if status:
            query = query.where(Report.status == status)
            
        result = await db.execute(query.order_by(desc(Report.updated_at)).offset(skip).limit(limit))
        return result.scalars().all()
    
    async def get_recent_reports(
        self,
        db: AsyncSession,
        days: int = 7,
        skip: int = 0,
        limit: int = 100
    ) -> List[Report]:
        """
        Get reports created or updated within the specified number of days
        """
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        result = await db.execute(
            select(Report).where(
                or_(
                    Report.created_at >= cutoff_date,
                    Report.updated_at >= cutoff_date
                )
            ).order_by(desc(Report.updated_at)).offset(skip).limit(limit)
        )
        return result.scalars().all()
    
    async def get_version_history(
        self,
        db: AsyncSession,
        original_report_id: int
    ) -> List[Report]:
        """
        Get the complete version history of a report
        """
        # First get the original report (with no previous version)
        result = await db.execute(
            select(Report).where(
                and_(
                    Report.id == original_report_id,
                    Report.previous_version_id == None
                )
            )
        )
        original_report = result.scalars().first()
        
        if not original_report:
            # If the provided report isn't the original, find the original
            current_report = await self.get(db, original_report_id)
            if not current_report:
                return []
                
            # Traverse back to find the original report
            while current_report.previous_version_id:
                result = await db.execute(select(Report).where(Report.id == current_report.previous_version_id))
                current_report = result.scalars().first()
            
            original_report = current_report
            
        # Get all versions starting from the original
        versions = [original_report]
        current_id = original_report.id
        
        # Follow the chain of next_versions
        while True:
            result = await db.execute(
                select(Report).where(Report.previous_version_id == current_id)
            )
            next_version = result.scalars().first()
            if not next_version:
                break
                
            versions.append(next_version)
            current_id = next_version.id
            
        return versions
    
    async def get_reports_count_by_status(self, db: AsyncSession) -> Dict[str, int]:
        """
        Get count of reports grouped by status
        """
        result = await db.execute(
            select(Report.status, func.count(Report.id).label('count')).group_by(Report.status)
        )
        counts = result.all()
        return {status.name: count for status, count in counts}
    
    async def get_reports_count_by_type(self, db: AsyncSession) -> Dict[str, int]:
        """
        Get count of reports grouped by type
        """
        result = await db.execute(
            select(Report.report_type, func.count(Report.id).label('count')).group_by(Report.report_type)
        )
        counts = result.all()
        return {report_type.name: count for report_type, count in counts}
    
    async def update_status(
        self,
        db: AsyncSession,
        report_id: int,
        new_status: ReportStatusEnum,
        updated_by: int
    ) -> Optional[Report]:
        """
        Update the status of a report
        """
        result = await db.execute(select(Report).where(Report.id == report_id))
        report = result.scalars().first()
        
        if not report:
            return None
            
        report.status = new_status
        report.updated_by = updated_by
        report.updated_at = datetime.utcnow()
        
        try:
            await db.commit()
            await db.refresh(report)
            return report
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error updating report status: {str(e)}"
            )
    
    async def assign_reviewer(
        self,
        db: AsyncSession,
        report_id: int,
        reviewer_id: int,
        updated_by: int
    ) -> Optional[Report]:
        """
        Assign a reviewer to a report
        """
        result = await db.execute(select(Report).where(Report.id == report_id))
        report = result.scalars().first()
        
        if not report:
            return None
            
        report.reviewer_id = reviewer_id
        report.updated_by = updated_by
        report.updated_at = datetime.utcnow()
        
        if report.status == ReportStatusEnum.DRAFT:
            report.status = ReportStatusEnum.PENDING_REVIEW
        
        try:
            await db.commit()
            await db.refresh(report)
            return report
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error assigning reviewer: {str(e)}"
            )
    
    async def create_new_version(
        self,
        db: AsyncSession,
        previous_report_id: int,
        report_data: Dict[str, Any],
        created_by: int
    ) -> Optional[Report]:
        """
        Create a new version of an existing report
        """
        result = await db.execute(select(Report).where(Report.id == previous_report_id))
        previous_report = result.scalars().first()
        
        if not previous_report:
            return None
            
        # Create new report with reference to previous version
        new_report = Report(
            **report_data,
            previous_version_id=previous_report_id,
            created_by=created_by,
            updated_by=created_by
        )
        
        try:
            db.add(new_report)
            await db.commit()
            await db.refresh(new_report)
            return new_report
        except SQLAlchemyError as e:
            await db.rollback()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error creating new report version: {str(e)}"
            )