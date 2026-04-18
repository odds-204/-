from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, File, UploadFile

from backend.core.analytics_engine import AnalyticsEngine
from backend.core.config import DATA_DIR

router = APIRouter()
engine = AnalyticsEngine.get_instance()


@router.post('/upload')
async def upload_csv(file: UploadFile = File(...)):
    destination = DATA_DIR / file.filename
    content = await file.read()
    destination.write_bytes(content)
    job_id = engine.create_job(str(destination), Path(file.filename).stem)
    return {'job_id': job_id}


@router.get('/status/{job_id}')
def get_status(job_id: str):
    return engine.get_status(job_id)
