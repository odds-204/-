from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import pandas as pd
from jinja2 import Template

from .models import AnalysisConfig
from .utils import safe_json_dump


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>用户旅程分析报告</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; }
    h1, h2 { color: #333; }
    pre { background: #f5f5f5; padding: 12px; white-space: pre-wrap; }
    .card { border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
  </style>
</head>
<body>
  <h1>用户旅程分析报告</h1>
  <div class="card"><h2>元信息</h2><pre>{{ meta }}</pre></div>
  <div class="card"><h2>预处理</h2><pre>{{ preprocessing }}</pre></div>
  <div class="card"><h2>分群</h2><pre>{{ clustering }}</pre></div>
  <div class="card"><h2>网络</h2><pre>{{ network }}</pre></div>
  <div class="card"><h2>痛点摘要</h2><pre>{{ pain_points_summary }}</pre></div>
</body>
</html>
"""


def build_final_analysis_package(
    dataset_name: str,
    preprocessing_report: Dict,
    df_with_node: pd.DataFrame,
    journeys_with_stage: List[Dict],
    cluster_labels,
    cluster_profiles: Dict,
    transition_graph,
    stage_graph,
    network_metrics: Dict,
    pain_points: List[Dict],
    llm_reports: Dict,
    config: AnalysisConfig | None = None,
) -> Dict:
    config = config or AnalysisConfig()
    stage_distribution = df_with_node['stage'].value_counts(normalize=True).round(4).to_dict() if not df_with_node.empty else {}
    avg_stages_per_journey = round(float(df_with_node.groupby('session_id')['stage'].nunique().mean()), 2) if not df_with_node.empty else 0.0

    top_pagerank_nodes = [k for k, _ in sorted(network_metrics.get('pagerank', {}).items(), key=lambda x: x[1], reverse=True)[:10]]
    stage_flow = {f'{u}->{v}': int(d.get('weight', 0)) for u, v, d in stage_graph.edges(data=True)}

    pp_counter = Counter()
    pp_reason_counter = {}
    for pp in pain_points:
        node_id = pp.get('node_id') or 'unknown'
        pp_counter[node_id] += 1
        key = f"{pp['session_id']}_{pp['event_index']}"
        pp_reason_counter.setdefault(node_id, []).append(llm_reports.get(key))

    pain_points_summary = []
    for node_id, frequency in pp_counter.most_common(20):
        reasons = [x for x in pp_reason_counter.get(node_id, []) if x]
        typical_reason = Counter(reasons).most_common(1)[0][0] if reasons else '暂无归因'
        pain_points_summary.append({'node_id': node_id, 'frequency': int(frequency), 'typical_reason': typical_reason})

    labels_dict = {str(idx): int(val) for idx, val in cluster_labels.to_dict().items()} if hasattr(cluster_labels, 'to_dict') else {}

    package = {
        'meta': {
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'dataset_name': dataset_name,
            'total_sessions': int(df_with_node['session_id'].nunique()) if not df_with_node.empty else 0,
        },
        'preprocessing': preprocessing_report,
        'segmentation': {
            'stage_distribution': stage_distribution,
            'avg_stages_per_journey': avg_stages_per_journey,
        },
        'clustering': {
            'k': int(cluster_profiles.get('k', 0)),
            'cluster_profiles': cluster_profiles.get('profiles', []),
            'labels': labels_dict,
        },
        'network': {
            'micro': {
                'node_count': int(transition_graph.number_of_nodes()),
                'edge_count': int(transition_graph.number_of_edges()),
                'top_pagerank_nodes': top_pagerank_nodes,
                'bottleneck_nodes': network_metrics.get('bottleneck_nodes', []),
            },
            'macro': {
                'stage_flow': stage_flow,
            },
        },
        'pain_points_summary': pain_points_summary,
        'journeys_sample': journeys_with_stage[:config.output_sample_journeys],
    }
    return package


def export_final_package(package: Dict, output_dir: str | Path, export_html: bool = True) -> Dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / 'final_analysis_package.json'
    safe_json_dump(package, json_path)

    outputs = {'json': str(json_path)}
    if export_html:
        html_path = output_dir / 'analysis_report.html'
        html = Template(HTML_TEMPLATE).render(
            meta=package['meta'],
            preprocessing=package['preprocessing'],
            clustering=package['clustering'],
            network=package['network'],
            pain_points_summary=package['pain_points_summary'],
        )
        html_path.write_text(html, encoding='utf-8')
        outputs['html'] = str(html_path)
    return outputs
