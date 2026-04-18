from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict
import uuid

from user_journey_analytics import (
    AnalysisConfig,
    PreprocessingConfig,
    build_final_analysis_package,
    export_final_package,
    preprocess_csv,
    run_ml_llm_analysis,
    run_statistics_analysis,
)
from backend.core.config import OUTPUT_DIR


class AnalyticsEngine:
    _instance = None

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.latest_result: Dict[str, Any] | None = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def create_job(self, csv_path: str, dataset_name: str | None = None) -> str:
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = {'status': 'processing', 'progress': 0.0, 'result': None, 'error': None}
        self.executor.submit(self._run_pipeline, job_id, csv_path, dataset_name or Path(csv_path).stem)
        return job_id

    def _run_pipeline(self, job_id: str, csv_path: str, dataset_name: str):
        try:
            self.jobs[job_id]['progress'] = 0.1
            df_clean, journeys_clean, preprocessing_report = preprocess_csv(csv_path, PreprocessingConfig())
            self.jobs[job_id]['progress'] = 0.4
            stats_result = run_statistics_analysis(df_clean, journeys_clean, AnalysisConfig())
            self.jobs[job_id]['progress'] = 0.7
            ml_result = run_ml_llm_analysis(stats_result['journeys_with_stage'], stats_result['df_with_node'], stats_result['network_metrics'], AnalysisConfig())
            package = build_final_analysis_package(
                dataset_name=dataset_name,
                preprocessing_report=preprocessing_report,
                df_with_node=stats_result['df_with_node'],
                journeys_with_stage=stats_result['journeys_with_stage'],
                cluster_labels=stats_result['cluster_labels'],
                cluster_profiles=stats_result['cluster_profiles'],
                transition_graph=stats_result['transition_graph'],
                stage_graph=stats_result['stage_graph'],
                network_metrics=stats_result['network_metrics'],
                pain_points=ml_result['pain_points'],
                llm_reports=ml_result['llm_reports'],
                config=AnalysisConfig(),
            )
            export_final_package(package, OUTPUT_DIR / dataset_name)
            result = {
                'package': package,
                'stats_result': stats_result,
                'ml_result': ml_result,
            }
            self.jobs[job_id]['result'] = result
            self.jobs[job_id]['status'] = 'done'
            self.jobs[job_id]['progress'] = 1.0
            self.latest_result = result
        except Exception as exc:
            self.jobs[job_id]['status'] = 'failed'
            self.jobs[job_id]['error'] = str(exc)
            self.jobs[job_id]['progress'] = 1.0

    def get_status(self, job_id: str) -> Dict[str, Any]:
        return self.jobs.get(job_id, {'status': 'not_found', 'progress': 0.0})

    def get_latest_result(self):
        return self.latest_result
