from __future__ import annotations

from typing import Dict, List
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ACTION_SYMBOLS = {
    'view': 'circle',
    'navigate': 'circle-open',
    'interact': 'triangle-up',
    'select': 'diamond',
    'input': 'square',
    'submit': 'triangle-right',
    'wait': 'hourglass',
    'error': 'diamond',
    'complete': 'star',
    'exit': 'x',
}

ACTION_COLORS = {
    'view': '#1f77b4',
    'navigate': '#6baed6',
    'interact': '#2ca02c',
    'select': '#17becf',
    'input': '#00bcd4',
    'submit': '#9467bd',
    'wait': '#7f7f7f',
    'error': '#d62728',
    'complete': '#d4a017',
    'exit': '#8c8c8c',
}

STAGE_COLORS = {
    'exploration': '#F0F0F0',
    'interaction': '#D4F0D4',
    'blocked': '#F0D4D4',
    'completion': '#F0E6D4',
    'exit': '#E0E0E0',
}


class UserJourneyPlot:
    def __init__(self, journey: dict):
        self.journey = journey
        self.fig = make_subplots(specs=[[{'secondary_y': True}]])

    def add_timeline(self) -> 'UserJourneyPlot':
        events = self.journey.get('events', [])
        x = [pd.to_datetime(e.get('event_start')) for e in events]
        y = [0] * len(events)
        hover = [
            f"action_type={e.get('action_type')}<br>screen_name={e.get('screen_name')}<br>context_name={e.get('context_name')}<br>event_start={e.get('event_start')}<br>message_content={e.get('message_content')}<br>stage={e.get('stage')}"
            for e in events
        ]
        self.fig.add_trace(go.Scatter(
            x=x,
            y=y,
            mode='lines+markers',
            line=dict(color='#999999', width=1),
            marker=dict(
                size=11,
                color=[ACTION_COLORS.get(e.get('action_type'), '#999999') for e in events],
                symbol=[ACTION_SYMBOLS.get(e.get('action_type'), 'circle') for e in events],
            ),
            text=hover,
            hovertemplate='%{text}<extra></extra>',
            name='events'
        ), secondary_y=False)
        return self

    def add_stage_bands(self) -> 'UserJourneyPlot':
        events = self.journey.get('events', [])
        for event in events:
            start = pd.to_datetime(event.get('event_start'))
            end = pd.to_datetime(event.get('event_end'))
            stage = event.get('stage')
            self.fig.add_vrect(x0=start, x1=end, fillcolor=STAGE_COLORS.get(stage, '#EFEFEF'), opacity=0.25, line_width=0)
        return self

    def add_pain_point_markers(self, pain_points: list, llm_reports: Dict[str, str] | None = None) -> 'UserJourneyPlot':
        llm_reports = llm_reports or {}
        session_points = [p for p in pain_points if p.get('session_id') == self.journey.get('session_id')]
        if not session_points:
            return self
        xs, ys, texts = [], [], []
        index_map = {e.get('event_index'): e for e in self.journey.get('events', [])}
        for pp in session_points:
            event = index_map.get(pp.get('event_index'))
            if not event:
                continue
            xs.append(pd.to_datetime(event.get('event_start')))
            ys.append(0)
            key = f"{pp['session_id']}_{pp['event_index']}"
            texts.append(f"触发规则: {', '.join(pp.get('trigger_rules', []))}<br>归因: {llm_reports.get(key, '暂无')}" )
        self.fig.add_trace(go.Scatter(
            x=xs, y=ys, mode='markers',
            marker=dict(symbol='x', size=16, color='red'),
            name='pain_points',
            text=texts, hovertemplate='%{text}<extra></extra>'
        ), secondary_y=False)
        return self

    def add_emotion_trace(self) -> 'UserJourneyPlot':
        events = [e for e in self.journey.get('events', []) if e.get('emotion_score') is not None]
        if not events:
            return self
        self.fig.add_trace(go.Scatter(
            x=[pd.to_datetime(e.get('event_start')) for e in events],
            y=[e.get('emotion_score') for e in events],
            mode='lines+markers',
            name='emotion_score'
        ), secondary_y=True)
        return self

    def set_layout(self, title: str = None) -> 'UserJourneyPlot':
        self.fig.update_layout(
            title=title or f"Journey Timeline - {self.journey.get('session_id')}",
            template='plotly_white',
            showlegend=True,
            hovermode='closest'
        )
        self.fig.update_yaxes(visible=False, secondary_y=False)
        self.fig.update_yaxes(title_text='emotion_score', range=[-1, 1], secondary_y=True)
        self.fig.update_xaxes(title_text='event_start')
        return self

    def show(self):
        self.fig.show()

    def to_json(self) -> str:
        return self.fig.to_json()

    @staticmethod
    def compare_journeys(journeys: List[dict], limit: int = 5) -> go.Figure:
        fig = go.Figure()
        subset = journeys[:limit]
        for idx, journey in enumerate(subset):
            events = journey.get('events', [])
            fig.add_trace(go.Scatter(
                x=[pd.to_datetime(e.get('event_start')) for e in events],
                y=[journey.get('session_id')] * len(events),
                mode='lines+markers',
                marker=dict(size=9, color=[ACTION_COLORS.get(e.get('action_type'), '#999999') for e in events]),
                line=dict(width=1),
                name=journey.get('session_id'),
                text=[f"{e.get('action_type')} | {e.get('screen_name')} | {e.get('stage')}" for e in events],
                hovertemplate='%{text}<extra></extra>'
            ))
        fig.update_layout(title='Journey Comparison', template='plotly_white', yaxis_title='session_id', xaxis_title='event_start')
        return fig
