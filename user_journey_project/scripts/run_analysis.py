from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from user_journey_analytics import (
    AnalysisConfig,
    PreprocessingConfig,
    build_final_analysis_package,
    export_final_package,
    preprocess_csv,
    run_ml_llm_analysis,
    run_statistics_analysis,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--dataset-name', default='synthetic_dataset')
    parser.add_argument('--output-dir', default='analysis_outputs')
    args = parser.parse_args()

    df_clean, journeys_clean, preprocessing_report = preprocess_csv(args.input, PreprocessingConfig())
    stats_result = run_statistics_analysis(df_clean, journeys_clean, AnalysisConfig())
    ml_result = run_ml_llm_analysis(
        stats_result['journeys_with_stage'],
        stats_result['df_with_node'],
        stats_result['network_metrics'],
        AnalysisConfig(),
    )
    package = build_final_analysis_package(
        dataset_name=args.dataset_name,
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
    outputs = export_final_package(package, Path(args.output_dir) / args.dataset_name)
    print('analysis outputs:', outputs)

if __name__ == '__main__':
    main()
