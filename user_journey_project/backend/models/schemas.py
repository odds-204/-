from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class UploadResponse(BaseModel):
    job_id: str


class StatusResponse(BaseModel):
    status: str
    progress: float


class JourneyResponse(BaseModel):
    session_id: str
    user_id: str
    session_start: str
    session_end: str
    attributes: Dict[str, Optional[str]]
    events: List[Dict[str, Any]]
    pain_points: List[Dict[str, Any]]
    llm_reports: Dict[str, str]
