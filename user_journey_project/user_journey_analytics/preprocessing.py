from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .models import PreprocessingConfig, ALLOWED_ACTION_TYPES
from .utils import IssueCollector, coerce_bool, ensure_utf8, normalize_null_value, parse_datetime_columns, to_iso


REQUIRED_COLUMNS = [
    'user_id', 'session_id', 'session_start', 'session_end',
    'event_index', 'event_start', 'event_end', 'action_type'
]

ALL_COLUMNS = [
    'user_id', 'session_id', 'session_start', 'session_end', 'channel', 'device_type', 'platform',
    'event_index', 'event_id', 'event_start', 'event_end', 'screen_name', 'context_name', 'action_type',
    'target_name', 'target_type', 'success_flag', 'error_code', 'message_content', 'emotion_score'
]


def preprocess_csv(csv_path: str | Path, config: PreprocessingConfig | None = None) -> Tuple[pd.DataFrame, List[Dict], Dict]:
    config = config or PreprocessingConfig()
    issues = IssueCollector()
    ensure_utf8(csv_path)

    df = pd.read_csv(csv_path, encoding='utf-8')
    input_rows = len(df)
    input_sessions = int(df['session_id'].nunique()) if 'session_id' in df.columns else 0

    for col in ALL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[ALL_COLUMNS].copy()
    df = df.applymap(normalize_null_value)
    df = parse_datetime_columns(df, ['session_start', 'session_end', 'event_start', 'event_end'])

    dropped_rows = 0
    fixed_event_index_sessions = 0
    filled_event_end_count = 0
    rejected_sessions = set()

    # required field checks
    required_mask = df[REQUIRED_COLUMNS].notna().all(axis=1)
    if (~required_mask).any():
        dropped_rows += int((~required_mask).sum())
        bad_sessions = df.loc[~required_mask, 'session_id'].dropna().astype(str).tolist()
        for sid in bad_sessions[:20]:
            issues.add(f'session {sid} 存在必填字段缺失，对应事件行已丢弃')
        df = df.loc[required_mask].copy()

    # action validation
    allowed_actions = set(config.allowed_action_types or list(ALLOWED_ACTION_TYPES))
    invalid_action_mask = ~df['action_type'].isin(allowed_actions)
    if invalid_action_mask.any():
        count = int(invalid_action_mask.sum())
        if config.invalid_action_strategy == 'other':
            df.loc[invalid_action_mask, 'action_type'] = 'other'
            issues.add(f'发现 {count} 行非法 action_type，已归为 other')
        else:
            dropped_rows += count
            for sid in df.loc[invalid_action_mask, 'session_id'].dropna().astype(str).tolist()[:20]:
                issues.add(f'session {sid} 存在非法 action_type，对应事件行已丢弃')
            df = df.loc[~invalid_action_mask].copy()

    # emotion validation
    emotion_mask = df['emotion_score'].notna()
    if emotion_mask.any():
        numeric = pd.to_numeric(df.loc[emotion_mask, 'emotion_score'], errors='coerce')
        bad = (numeric < -1.0) | (numeric > 1.0) | numeric.isna()
        if bad.any():
            idx = numeric.index[bad]
            df.loc[idx, 'emotion_score'] = pd.NA
            for sid in df.loc[idx, 'session_id'].astype(str).tolist()[:20]:
                issues.add(f'session {sid} 存在越界 emotion_score，已置空')
        good_idx = numeric.index[~bad]
        df.loc[good_idx, 'emotion_score'] = numeric.loc[good_idx]

    # success_flag validation
    parsed_success = df['success_flag'].map(coerce_bool)
    invalid_success = df['success_flag'].notna() & parsed_success.isna()
    if invalid_success.any():
        for sid in df.loc[invalid_success, 'session_id'].astype(str).tolist()[:20]:
            issues.add(f'session {sid} 存在非法 success_flag，已置空')
    df['success_flag'] = parsed_success

    session_groups = []
    for session_id, sdf in df.groupby('session_id', sort=False):
        sdf = sdf.copy().sort_values(['event_start', 'event_end', 'event_index'], kind='mergesort').reset_index(drop=True)
        reject_session = False

        # drop same-time duplicate events keeping first
        before = len(sdf)
        sdf = sdf.drop_duplicates(subset=['event_start', 'action_type', 'screen_name', 'context_name'], keep='first').reset_index(drop=True)
        dropped_rows += before - len(sdf)

        if sdf.empty:
            rejected_sessions.add(session_id)
            continue

        session_start = sdf['session_start'].iloc[0]
        session_end = sdf['session_end'].iloc[0]
        tol = config.event_boundary_fix_tolerance_seconds

        # boundary check and repair
        if ((sdf['event_start'] < session_start) | (sdf['event_end'] > session_end)).any():
            for idx, row in sdf.iterrows():
                if row['event_start'] < session_start:
                    delta = (session_start - row['event_start']).total_seconds()
                    if delta <= tol:
                        sdf.at[idx, 'event_start'] = session_start
                        issues.add(f'session {session_id} 事件时间超出会话范围已截断')
                    else:
                        reject_session = True
                        issues.add(f'session {session_id} 因事件开始时间严重超出会话范围被丢弃')
                        break
                if row['event_end'] > session_end:
                    delta = (row['event_end'] - session_end).total_seconds()
                    if delta <= tol:
                        sdf.at[idx, 'event_end'] = session_end
                        issues.add(f'session {session_id} 事件时间超出会话范围已截断')
                    else:
                        reject_session = True
                        issues.add(f'session {session_id} 因事件结束时间严重超出会话范围被丢弃')
                        break
        if reject_session:
            rejected_sessions.add(session_id)
            continue

        # fill missing event_end if enabled
        if config.fill_missing_event_end:
            for i in range(len(sdf)):
                if pd.isna(sdf.at[i, 'event_end']):
                    if i < len(sdf) - 1 and pd.notna(sdf.at[i + 1, 'event_start']):
                        sdf.at[i, 'event_end'] = sdf.at[i + 1, 'event_start']
                    else:
                        sdf.at[i, 'event_end'] = session_end
                    filled_event_end_count += 1

        # reindex when duplicate / disorder
        original_index = pd.to_numeric(sdf['event_index'], errors='coerce')
        if original_index.isna().any() or not original_index.is_monotonic_increasing or original_index.duplicated().any():
            fixed_event_index_sessions += 1
            sdf['event_index'] = np.arange(1, len(sdf) + 1)
            issues.add(f'session {session_id} 的 event_index 已按时间重新生成')
        else:
            sdf['event_index'] = original_index.astype(int)
            if not (sdf['event_index'].values == np.arange(1, len(sdf) + 1)).all():
                fixed_event_index_sessions += 1
                sdf['event_index'] = np.arange(1, len(sdf) + 1)
                issues.add(f'session {session_id} 的 event_index 已标准化')

        # continuity checks
        prev_end = None
        severe_overlap = False
        for i in range(len(sdf)):
            cur_start = sdf.at[i, 'event_start']
            cur_end = sdf.at[i, 'event_end']
            if pd.isna(cur_end) and config.fill_missing_event_end:
                cur_end = session_end
                sdf.at[i, 'event_end'] = cur_end
            if prev_end is not None:
                if cur_start < prev_end:
                    overlap = (prev_end - cur_start).total_seconds()
                    if overlap <= config.overlap_fix_tolerance_seconds:
                        sdf.at[i, 'event_start'] = prev_end
                    else:
                        severe_overlap = True
                        issues.add(f'session {session_id} 因事件严重重叠或逆序被丢弃')
                        break
            if sdf.at[i, 'event_start'] > cur_end:
                severe_overlap = True
                issues.add(f'session {session_id} 存在 event_start > event_end，已丢弃')
                break
            prev_end = sdf.at[i, 'event_end']
        if severe_overlap:
            rejected_sessions.add(session_id)
            continue

        # screen fill from previous view event screen_name
        if config.fill_missing_screen_name:
            latest_view_screen = None
            for i in range(len(sdf)):
                if sdf.at[i, 'action_type'] == 'view' and pd.notna(sdf.at[i, 'screen_name']):
                    latest_view_screen = sdf.at[i, 'screen_name']
                elif pd.isna(sdf.at[i, 'screen_name']) and latest_view_screen is not None:
                    sdf.at[i, 'screen_name'] = latest_view_screen

        session_groups.append(sdf)

    if session_groups:
        df_clean = pd.concat(session_groups, ignore_index=True)
    else:
        df_clean = pd.DataFrame(columns=ALL_COLUMNS)

    # derived features
    df_clean = df_clean.sort_values(['session_id', 'event_index']).reset_index(drop=True)
    df_clean['event_duration'] = (df_clean['event_end'] - df_clean['event_start']).dt.total_seconds()
    df_clean['time_since_prev'] = df_clean.groupby('session_id')['event_start'].diff().dt.total_seconds()
    df_clean['prev_action'] = df_clean.groupby('session_id')['action_type'].shift(1)
    df_clean['prev_screen'] = df_clean.groupby('session_id')['screen_name'].shift(1)
    df_clean['prev_context'] = df_clean.groupby('session_id')['context_name'].shift(1)

    journeys_clean: List[Dict] = []
    kept_sessions = []
    for session_id, sdf in df_clean.groupby('session_id', sort=False):
        sdf = sdf.sort_values('event_index').reset_index(drop=True)
        session_duration = (sdf['session_end'].iloc[0] - sdf['session_start'].iloc[0]).total_seconds()
        interactive = sdf['action_type'].isin(['interact', 'input', 'submit']).any()
        if len(sdf) <= 1:
            rejected_sessions.add(session_id)
            continue
        if session_duration < 1:
            rejected_sessions.add(session_id)
            continue
        if (not config.keep_browse_only_sessions) and (not interactive):
            only_browse = sdf['action_type'].isin(['view', 'navigate']).all()
            if only_browse:
                rejected_sessions.add(session_id)
                continue

        event_fields = config.export_event_fields or [
            'event_index', 'event_id', 'event_start', 'event_end', 'screen_name', 'context_name', 'action_type',
            'target_name', 'target_type', 'success_flag', 'error_code', 'message_content', 'emotion_score',
            'event_duration', 'time_since_prev', 'prev_action', 'prev_screen', 'prev_context'
        ]
        events = []
        for _, row in sdf.iterrows():
            event = {field: to_iso(row[field]) for field in event_fields if field in row.index}
            events.append(event)

        journeys_clean.append({
            'session_id': session_id,
            'user_id': sdf['user_id'].iloc[0],
            'session_start': to_iso(sdf['session_start'].iloc[0]),
            'session_end': to_iso(sdf['session_end'].iloc[0]),
            'attributes': {
                'channel': sdf['channel'].iloc[0] if pd.notna(sdf['channel'].iloc[0]) else None,
                'device_type': sdf['device_type'].iloc[0] if pd.notna(sdf['device_type'].iloc[0]) else None,
                'platform': sdf['platform'].iloc[0] if pd.notna(sdf['platform'].iloc[0]) else None,
            },
            'events': events,
        })
        kept_sessions.append(session_id)

    df_clean = df_clean[df_clean['session_id'].isin(kept_sessions)].reset_index(drop=True)

    action_distribution = df_clean['action_type'].value_counts(normalize=True).round(4).to_dict() if not df_clean.empty else {}
    avg_events_per_session = round(float(df_clean.groupby('session_id').size().mean()), 2) if not df_clean.empty else 0.0

    preprocessing_report = {
        'input_rows': int(input_rows),
        'input_sessions': int(input_sessions),
        'dropped_rows': int(dropped_rows),
        'fixed_event_index_sessions': int(fixed_event_index_sessions),
        'filled_event_end_count': int(filled_event_end_count),
        'rejected_sessions': int(len(rejected_sessions)),
        'output_sessions': int(len(kept_sessions)),
        'avg_events_per_session': avg_events_per_session,
        'action_distribution': action_distribution,
        'quality_issues': issues.issues,
    }
    return df_clean, journeys_clean, preprocessing_report
