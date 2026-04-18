from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.core.analytics_engine import AnalyticsEngine
from user_journey_analytics.visualization import UserJourneyPlot

router = APIRouter()
engine = AnalyticsEngine.get_instance()


@router.get('/journey/{session_id}')
def get_journey(session_id: str):
    result = engine.get_latest_result()
    if not result:
        raise HTTPException(status_code=404, detail='No analysis result loaded')
    journeys = result['stats_result']['journeys_with_stage']
    journey = next((j for j in journeys if j['session_id'] == session_id), None)
    if not journey:
        raise HTTPException(status_code=404, detail='Session not found')
    pain_points = [p for p in result['ml_result']['pain_points'] if p['session_id'] == session_id]
    llm_reports = {k: v for k, v in result['ml_result']['llm_reports'].items() if k.startswith(session_id + '_')}
    return {**journey, 'pain_points': pain_points, 'llm_reports': llm_reports}


@router.get('/journey/{session_id}/plot')
def get_journey_plot(session_id: str):
    result = engine.get_latest_result()
    if not result:
        raise HTTPException(status_code=404, detail='No analysis result loaded')
    journeys = result['stats_result']['journeys_with_stage']
    journey = next((j for j in journeys if j['session_id'] == session_id), None)
    if not journey:
        raise HTTPException(status_code=404, detail='Session not found')
    plot = UserJourneyPlot(journey).add_stage_bands().add_timeline().add_pain_point_markers(result['ml_result']['pain_points'], result['ml_result']['llm_reports']).add_emotion_trace().set_layout()
    return {'figure_json': plot.to_json()}
