from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple
import math
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans, DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .models import AnalysisConfig
from .utils import patternize_screen_name


def assign_stages_to_journey(journey: Dict, gap_seconds: int = 10) -> Dict:
    current_stage = 'exploration'
    browse_count = 0
    events = journey['events']
    for i, event in enumerate(events):
        action = event.get('action_type')
        if action == 'error':
            current_stage = 'blocked'
            browse_count = 0
        elif action == 'complete':
            current_stage = 'completion'
            browse_count = 0
        elif action == 'exit':
            current_stage = 'exit'
            browse_count = 0
        elif action in ('interact', 'select', 'input', 'submit'):
            if current_stage in ('exploration', 'blocked'):
                current_stage = 'interaction'
            browse_count = 0
        elif action in ('view', 'navigate'):
            browse_count += 1
            if current_stage in ('interaction', 'blocked') and browse_count >= 3:
                current_stage = 'exploration'
                browse_count = 0
        else:
            browse_count = 0

        if i > 0:
            prev = pd.Timestamp(events[i - 1]['event_start'])
            cur = pd.Timestamp(event['event_start'])
            gap = (cur - prev).total_seconds()
            if gap > gap_seconds and current_stage not in ('completion', 'exit'):
                current_stage = 'blocked'
                browse_count = 0

        event['stage'] = current_stage
    return journey


def build_initial_node_id(row: pd.Series) -> str:
    action = row.get('action_type') or 'unknown'
    screen = row.get('screen_name')
    context = row.get('context_name')
    if pd.notna(context) and context not in (None, ''):
        return f'{action}@{screen}#{context}'
    if pd.notna(screen) and screen not in (None, ''):
        return f'{action}@{screen}'
    return str(action)


def node_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for node_id, sdf in df.groupby('node_id_initial'):
        success_known = sdf['success_flag'].notna()
        success_rate = float(sdf.loc[success_known, 'success_flag'].mean()) if success_known.any() else np.nan
        error_rate = float(((sdf['action_type'] == 'error') | sdf['error_code'].notna()).mean())
        stage_dist = sdf['stage'].value_counts(normalize=True).to_dict()
        rows.append({
            'node_id_initial': node_id,
            'count': int(len(sdf)),
            'avg_duration': float(sdf['event_duration'].mean()),
            'success_rate': success_rate,
            'error_rate': error_rate,
            'stage_distribution': stage_dist,
        })
    return pd.DataFrame(rows)


def split_and_merge_nodes(df: pd.DataFrame, config: AnalysisConfig) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    df = df.copy()
    df['node_id_initial'] = df.apply(build_initial_node_id, axis=1)
    mapping: Dict[str, List[str]] = defaultdict(list)
    final_node = []

    stats_df = node_statistics(df)
    stats_map = {row['node_id_initial']: row for _, row in stats_df.iterrows()}

    for node_id, sdf in df.groupby('node_id_initial'):
        row = stats_map[node_id]
        stage_dist = row['stage_distribution'] or {}
        success_rate = row['success_rate']
        count = row['count']
        base_ids = []

        # low frequency merge candidate
        if count < config.low_freq_node_threshold:
            base_ids = ['other']
        else:
            stage_split = [stage for stage, ratio in stage_dist.items() if ratio > 0.2]
            if len(stage_split) >= 2:
                base_ids = [f'{node_id}__stage_{stage}' for stage in stage_split]
            elif not math.isnan(success_rate) and config.success_split_min_samples <= count and 0.3 <= success_rate <= 0.7:
                base_ids = [f'{node_id}__success', f'{node_id}__failure']
            else:
                # device split
                if sdf['device_type'].notna().sum() > 0 and sdf['device_type'].nunique(dropna=True) >= 2:
                    contingency = pd.crosstab(sdf['device_type'].fillna('unknown'), sdf['success_flag'].fillna(False))
                    if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
                        try:
                            _, p, _, _ = chi2_contingency(contingency)
                        except ValueError:
                            p = 1.0
                        if p < config.device_split_p_threshold:
                            major_devices = sdf['device_type'].dropna().value_counts().index[:2].tolist()
                            base_ids = [f'{node_id}__device_{d}' for d in major_devices]
                if not base_ids:
                    durations = sdf['event_duration'].dropna().values.reshape(-1, 1)
                    if len(durations) >= config.gmm_duration_split_min_samples:
                        try:
                            gmm = GaussianMixture(n_components=2, random_state=42).fit(durations)
                            means = sorted(gmm.means_.flatten().tolist())
                            if abs(means[1] - means[0]) > max(1.0, np.std(durations)):
                                threshold = float(np.mean(means))
                                base_ids = [f'{node_id}__fast', f'{node_id}__slow']
                        except Exception:
                            pass
            if not base_ids:
                patterned_screen = patternize_screen_name(sdf['screen_name'].iloc[0])
                action = sdf['action_type'].iloc[0]
                if pd.notna(patterned_screen) and patterned_screen != sdf['screen_name'].iloc[0]:
                    base_ids = [f'{action}@{patterned_screen}']
                else:
                    base_ids = [node_id]

        mapping[node_id] = base_ids

    for _, row in df.iterrows():
        node_id = row['node_id_initial']
        assigned = mapping[node_id]
        if assigned == ['other']:
            final_node.append('other')
            continue
        if any('__stage_' in x for x in assigned):
            final_node.append(f"{node_id}__stage_{row['stage']}")
            continue
        if assigned == [f'{node_id}__success', f'{node_id}__failure']:
            final_node.append(f"{node_id}__{'success' if row['success_flag'] is True else 'failure'}")
            continue
        if any('__device_' in x for x in assigned):
            device = row['device_type'] if pd.notna(row['device_type']) else 'unknown'
            candidate = f'{node_id}__device_{device}'
            final_node.append(candidate if candidate in assigned else assigned[0])
            continue
        if any(x.endswith('__fast') or x.endswith('__slow') for x in assigned):
            vals = row['event_duration']
            node_durations = df[df['node_id_initial'] == node_id]['event_duration'].dropna()
            threshold = float(node_durations.median()) if not node_durations.empty else 0
            final_node.append(f"{node_id}__{'fast' if vals <= threshold else 'slow'}")
            continue
        final_node.append(assigned[0])

    df['node_id'] = final_node

    # pairwise merge by high transition probability
    transitions = Counter()
    outgoing = Counter()
    for _, sdf in df.sort_values(['session_id', 'event_index']).groupby('session_id'):
        nodes = sdf['node_id'].tolist()
        for a, b in zip(nodes, nodes[1:]):
            transitions[(a, b)] += 1
            outgoing[a] += 1

    merge_map = {}
    for (a, b), count in transitions.items():
        p_ab = count / max(outgoing[a], 1)
        p_ba = transitions.get((b, a), 0) / max(outgoing[b], 1)
        if p_ab > 0.8 and p_ba > 0.8 and a != b:
            merged = f'{a}_AND_{b}'
            merge_map[a] = merged
            merge_map[b] = merged

    if merge_map:
        df['node_id'] = df['node_id'].map(lambda x: merge_map.get(x, x))

    return df, dict(mapping)


def build_session_features(df: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    records = []
    action_cols = ['view', 'interact', 'input', 'error', 'complete']
    stage_cols = ['exploration', 'interaction', 'blocked', 'completion', 'exit']

    sequences = df.groupby('session_id')['action_type'].apply(lambda x: ' '.join(x.astype(str))).to_dict()
    vectorizer = TfidfVectorizer(max_features=config.tfidf_max_features)
    tfidf_matrix = vectorizer.fit_transform(sequences.values()) if sequences else None
    tfidf_feature_names = vectorizer.get_feature_names_out().tolist() if sequences else []
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), index=list(sequences.keys()), columns=[f'tfidf_{x}' for x in tfidf_feature_names]) if sequences else pd.DataFrame()

    for session_id, sdf in df.groupby('session_id'):
        total_duration = float((pd.to_datetime(sdf['session_end'].iloc[0]) - pd.to_datetime(sdf['session_start'].iloc[0])).total_seconds())
        event_count = len(sdf)
        record = {
            'session_id': session_id,
            'event_count': event_count,
            'total_duration': total_duration,
            'unique_screens': int(sdf['screen_name'].nunique(dropna=True)),
            'avg_time_between_events': float(pd.to_numeric(sdf['time_since_prev'], errors='coerce').dropna().mean() or 0.0),
            'interact_density': float(sdf['action_type'].isin(['interact', 'select', 'input', 'submit']).sum() / max(total_duration, 1.0)),
            'has_blocked': int((sdf['stage'] == 'blocked').any()),
            'completion_count': int((sdf['action_type'] == 'complete').sum()),
            'has_error': int(((sdf['action_type'] == 'error') | sdf['error_code'].notna()).any()),
            'has_failure': int((sdf['success_flag'] == False).any()),
            'ended_with_complete': int(sdf['action_type'].iloc[-1] == 'complete'),
        }
        action_dist = sdf['action_type'].value_counts(normalize=True).to_dict()
        for col in action_cols:
            record[f'pct_{col}'] = float(action_dist.get(col, 0.0))
        stage_dist = sdf['stage'].value_counts(normalize=True).to_dict()
        for col in stage_cols:
            record[f'pct_{col}'] = float(stage_dist.get(col, 0.0))
        records.append(record)

    feature_df = pd.DataFrame(records).set_index('session_id') if records else pd.DataFrame()
    if not tfidf_df.empty:
        feature_df = feature_df.join(tfidf_df, how='left').fillna(0.0)
    return feature_df


def cluster_sessions(feature_df: pd.DataFrame, config: AnalysisConfig):
    if feature_df.empty:
        return pd.Series(dtype=int), {'k': 0, 'profiles': []}

    scaler = StandardScaler()
    X = scaler.fit_transform(feature_df.values)
    best_k = min(max(config.cluster_k_min, 1), len(feature_df))
    best_score = -1
    best_model = None

    upper = min(config.cluster_k_max, len(feature_df) - 1) if len(feature_df) > 2 else 1
    if upper < 2:
        labels = pd.Series([0] * len(feature_df), index=feature_df.index)
        return labels, {'k': 1, 'profiles': [{'id': 0, 'size': int(len(feature_df)), 'description': '单一行为模式', 'avg_features': feature_df.mean().round(4).to_dict()}]}

    for k in range(config.cluster_k_min, upper + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(X, labels)
        if score > best_score:
            best_score = score
            best_k = k
            best_model = model

    if best_model is None:
        best_model = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X)

    labels = pd.Series(best_model.labels_, index=feature_df.index)
    dbscan = DBSCAN(eps=0.5, min_samples=5).fit(X)
    outlier_mask = dbscan.labels_ == -1

    profiles = []
    for cid in sorted(labels.unique()):
        members = feature_df[labels == cid]
        avg = members.mean().round(4).to_dict()
        desc = describe_cluster(avg)
        profiles.append({
            'id': int(cid),
            'size': int(len(members)),
            'description': desc,
            'avg_features': avg,
            'outlier_count_by_dbscan': int(outlier_mask[labels == cid].sum()),
        })

    return labels, {'k': int(best_model.n_clusters), 'profiles': profiles}


def describe_cluster(avg: Dict[str, float]) -> str:
    if avg.get('ended_with_complete', 0) > 0.7 and avg.get('pct_blocked', 0) < 0.1:
        return '高效完成型：交互密度高，阻塞率低，完成率高'
    if avg.get('pct_blocked', 0) > 0.2 or avg.get('has_error', 0) > 0.5:
        return '受阻重试型：错误/阻塞较多，流程效率偏低'
    if avg.get('pct_exploration', 0) > 0.6 and avg.get('ended_with_complete', 0) < 0.3:
        return '浏览犹豫型：探索占比高，转化较低'
    return '混合行为型：兼具浏览、交互与部分转化行为'


def build_graphs(df: pd.DataFrame, config: AnalysisConfig):
    transition_graph = nx.DiGraph()
    stage_graph = nx.DiGraph()
    success_numeric = pd.to_numeric(df['success_flag'], errors='coerce')
    node_success = success_numeric.groupby(df['node_id']).mean().to_dict()
    node_duration = df.groupby('node_id')['event_duration'].mean().to_dict()

    for _, sdf in df.sort_values(['session_id', 'event_index']).groupby('session_id'):
        rows = sdf[['node_id', 'stage']].to_dict('records')
        for a, b in zip(rows, rows[1:]):
            u, v = a['node_id'], b['node_id']
            if transition_graph.has_edge(u, v):
                transition_graph[u][v]['weight'] += 1
            else:
                transition_graph.add_edge(u, v, weight=1)

            su, sv = a['stage'], b['stage']
            if su != sv:
                if stage_graph.has_edge(su, sv):
                    stage_graph[su][sv]['weight'] += 1
                else:
                    stage_graph.add_edge(su, sv, weight=1)

    pagerank = nx.pagerank(transition_graph, weight='weight') if transition_graph.number_of_nodes() else {}
    betweenness = nx.betweenness_centrality(transition_graph, weight='weight') if transition_graph.number_of_nodes() else {}
    communities = []
    if transition_graph.number_of_nodes():
        try:
            communities = list(nx.community.louvain_communities(transition_graph.to_undirected(), weight='weight', seed=42))
        except Exception:
            communities = []

    pr_threshold = np.quantile(list(pagerank.values()), config.bottleneck_top_quantile) if pagerank else 1
    bt_threshold = np.quantile(list(betweenness.values()), config.bottleneck_top_quantile) if betweenness else 1
    global_mean = float(df['event_duration'].mean()) if not df.empty else 0.0
    global_std = float(df['event_duration'].std(ddof=0) or 0.0) if not df.empty else 0.0

    bottleneck_nodes = []
    for node in transition_graph.nodes():
        indeg = transition_graph.in_degree(node, weight='weight')
        outdeg = transition_graph.out_degree(node, weight='weight')
        success_rate = node_success.get(node, np.nan)
        avg_dur = node_duration.get(node, 0.0)
        cond1 = pagerank.get(node, 0) >= pr_threshold and (pd.isna(success_rate) or success_rate < 0.5)
        cond2 = betweenness.get(node, 0) >= bt_threshold and avg_dur > global_mean + global_std
        cond3 = indeg / max(outdeg, 1) > 2
        if cond1 or cond2 or cond3:
            bottleneck_nodes.append(node)

    community_labels = {}
    for cid, members in enumerate(communities):
        for node in members:
            community_labels[node] = cid

    network_metrics = {
        'pagerank': pagerank,
        'betweenness': betweenness,
        'bottleneck_nodes': bottleneck_nodes,
        'community_labels': community_labels,
        'weighted_in_degree': {n: transition_graph.in_degree(n, weight='weight') for n in transition_graph.nodes()},
        'weighted_out_degree': {n: transition_graph.out_degree(n, weight='weight') for n in transition_graph.nodes()},
    }
    return transition_graph, stage_graph, network_metrics


def run_statistics_analysis(df_clean: pd.DataFrame, journeys_clean: List[Dict], config: AnalysisConfig | None = None):
    config = config or AnalysisConfig()
    journeys_with_stage = [assign_stages_to_journey(dict(journey), gap_seconds=config.stage_block_gap_seconds) for journey in journeys_clean]

    stage_rows = []
    for journey in journeys_with_stage:
        for event in journey['events']:
            stage_rows.append((journey['session_id'], event['event_index'], event['stage']))
    stage_df = pd.DataFrame(stage_rows, columns=['session_id', 'event_index', 'stage'])

    df_with_stage = df_clean.merge(stage_df, on=['session_id', 'event_index'], how='left')
    df_with_node, node_mapping = split_and_merge_nodes(df_with_stage, config)
    feature_df = build_session_features(df_with_node, config)
    cluster_labels, cluster_profiles = cluster_sessions(feature_df, config)
    transition_graph, stage_graph, network_metrics = build_graphs(df_with_node, config)

    journey_map = {j['session_id']: j for j in journeys_with_stage}
    node_map = df_with_node[['session_id', 'event_index', 'node_id']].copy()
    for _, row in node_map.iterrows():
        journey = journey_map.get(row['session_id'])
        if journey:
            idx = int(row['event_index']) - 1
            if 0 <= idx < len(journey['events']):
                journey['events'][idx]['node_id'] = row['node_id']

    return {
        'df_with_stage': df_with_stage,
        'df_with_node': df_with_node,
        'journeys_with_stage': list(journey_map.values()),
        'cluster_labels': cluster_labels,
        'cluster_profiles': cluster_profiles,
        'transition_graph': transition_graph,
        'stage_graph': stage_graph,
        'network_metrics': {**network_metrics, 'node_mapping': node_mapping},
    }
