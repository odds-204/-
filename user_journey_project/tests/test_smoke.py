from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from user_journey_analytics import preprocess_csv, run_statistics_analysis, run_ml_llm_analysis


def test_smoke_pipeline():
    csv_path = ROOT / "data" / "ecommerce_journeys.csv"
    df_clean, journeys_clean, report = preprocess_csv(csv_path)
    assert len(df_clean) > 0
    assert len(journeys_clean) > 0
    stats = run_statistics_analysis(df_clean, journeys_clean)
    assert "df_with_node" in stats
    ml = run_ml_llm_analysis(stats["journeys_with_stage"], stats["df_with_node"], stats["network_metrics"])
    assert "pain_points" in ml
