from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.core.analytics_engine import AnalyticsEngine

router = APIRouter()
engine = AnalyticsEngine.get_instance()


def _require_result():
    result = engine.get_latest_result()
    if not result:
        raise HTTPException(status_code=404, detail='No analysis result loaded')
    return result


@router.get('/batch/overview')
def get_overview():
    result = _require_result()
    pkg = result['package']
    return {
        'meta': pkg['meta'],
        'preprocessing': pkg['preprocessing'],
        'segmentation': pkg['segmentation'],
        'pain_points_summary': pkg['pain_points_summary'],
    }


@router.get('/batch/network')
def get_network():
    result = _require_result()
    g = result['stats_result']['transition_graph']
    metrics = result['stats_result']['network_metrics']
    nodes = []
    for node in g.nodes():
        nodes.append({
            'id': node,
            'pagerank': metrics['pagerank'].get(node, 0),
            'betweenness': metrics['betweenness'].get(node, 0),
            'community': metrics['community_labels'].get(node),
            'is_bottleneck': node in metrics.get('bottleneck_nodes', []),
        })
    edges = [{'source': u, 'target': v, 'weight': d.get('weight', 1)} for u, v, d in g.edges(data=True)]
    return {'nodes': nodes, 'edges': edges}


@router.get('/batch/clusters')
def get_clusters():
    result = _require_result()
    labels = result['stats_result']['cluster_labels']
    profiles = result['stats_result']['cluster_profiles']
    return {'labels': labels.to_dict(), 'profiles': profiles.get('profiles', [])}
