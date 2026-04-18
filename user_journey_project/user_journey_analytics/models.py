from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


ALLOWED_ACTION_TYPES = {
    'view', 'navigate', 'interact', 'select', 'input',
    'submit', 'wait', 'error', 'complete', 'exit'
}


class RawEvent(BaseModel):
    user_id: str
    session_id: str
    session_start: Any
    session_end: Any
    channel: Optional[str] = None
    device_type: Optional[str] = None
    platform: Optional[str] = None
    event_index: int
    event_id: Optional[str] = None
    event_start: Any
    event_end: Any
    screen_name: Optional[str] = None
    context_name: Optional[str] = None
    action_type: str
    target_name: Optional[str] = None
    target_type: Optional[str] = None
    success_flag: Optional[bool] = None
    error_code: Optional[str] = None
    message_content: Optional[str] = None
    emotion_score: Optional[float] = None


class Journey(BaseModel):
    session_id: str
    user_id: str
    session_start: Any
    session_end: Any
    attributes: Dict[str, Optional[str]] = Field(default_factory=dict)
    events: List[Dict[str, Any]] = Field(default_factory=list)


class PreprocessingConfig(BaseModel):
    fill_missing_event_end: bool = True
    fill_missing_screen_name: bool = True
    keep_browse_only_sessions: bool = False
    invalid_action_strategy: str = 'drop'  # drop or other
    allowed_action_types: List[str] = Field(default_factory=lambda: sorted(ALLOWED_ACTION_TYPES))
    event_boundary_fix_tolerance_seconds: int = 2
    overlap_fix_tolerance_seconds: int = 2
    export_event_fields: Optional[List[str]] = None


class AnalysisConfig(BaseModel):
    cluster_k_min: int = 3
    cluster_k_max: int = 8
    tfidf_max_features: int = 50
    pain_point_context_window: int = 2
    bottleneck_top_quantile: float = 0.9
    stage_block_gap_seconds: int = 10
    low_freq_node_threshold: int = 5
    success_split_min_samples: int = 10
    device_split_p_threshold: float = 0.05
    gmm_duration_split_min_samples: int = 20
    output_sample_journeys: int = 5
    llm_backend: str = 'rule_based'  # rule_based/local_transformers/openai/deepseek
    llm_model_name: str = 'Qwen/Qwen2.5-1.5B-Instruct'
    llm_api_key: Optional[str] = None
    llm_api_base: Optional[str] = None
