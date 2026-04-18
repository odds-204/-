from __future__ import annotations

from collections import defaultdict
from typing import Dict, List
import numpy as np
import pandas as pd
import requests

from .models import AnalysisConfig


def locate_pain_points(journeys_with_stage: List[Dict], df_with_node: pd.DataFrame, network_metrics: Dict, config: AnalysisConfig) -> List[Dict]:
    pain_points = []
    action_stats = df_with_node.groupby('action_type')['event_duration'].agg(['mean', 'std']).fillna(0.0)
    bottlenecks = set(network_metrics.get('bottleneck_nodes', []))

    for journey in journeys_with_stage:
        events = journey['events']
        for idx, event in enumerate(events):
            trigger_rules = []
            action = event.get('action_type')
            duration = event.get('event_duration')
            screen = event.get('screen_name')
            node_id = event.get('node_id')
            stage = event.get('stage')

            if action == 'error' or event.get('error_code'):
                trigger_rules.append('action_error')
            if event.get('success_flag') is False:
                trigger_rules.append('failure_result')
            if duration is not None and action in action_stats.index:
                mean = float(action_stats.loc[action, 'mean'])
                std = float(action_stats.loc[action, 'std'])
                if duration > mean + 2 * std:
                    trigger_rules.append('abnormal_duration')
            if stage == 'blocked':
                trigger_rules.append('stage_blocked')
            if node_id in bottlenecks:
                trigger_rules.append('network_bottleneck')
            if idx > 0:
                prev_emo = events[idx - 1].get('emotion_score')
                cur_emo = event.get('emotion_score')
                if prev_emo is not None and cur_emo is not None:
                    try:
                        if float(prev_emo) - float(cur_emo) >= 0.5:
                            trigger_rules.append('emotion_drop')
                    except Exception:
                        pass

            if trigger_rules:
                start = max(0, idx - config.pain_point_context_window)
                end = min(len(events), idx + config.pain_point_context_window + 1)
                pain_points.append({
                    'session_id': journey['session_id'],
                    'event_index': event.get('event_index'),
                    'screen_name': screen,
                    'node_id': node_id,
                    'trigger_rules': trigger_rules,
                    'context_events': events[start:end],
                })
    return pain_points


def format_context_text(context_events: List[Dict]) -> str:
    lines = []
    for event in context_events:
        ts = str(event.get('event_start', ''))
        lines.append(
            f"[{event.get('event_index')}] {ts} - 用户在“{event.get('screen_name') or '未知页面'}”执行“{event.get('action_type') or '未知动作'}”"
            + (f"，系统提示“{event.get('message_content')}”" if event.get('message_content') else '')
        )
    return "\n".join(lines)


def build_prompt(pain_point: Dict) -> str:
    context_text = format_context_text(pain_point['context_events'])
    current_event = next((x for x in pain_point['context_events'] if x.get('event_index') == pain_point['event_index']), pain_point['context_events'][-1])
    return f'''你是一位用户行为分析专家。请分析以下用户旅程片段中遇到的问题。

【事件序列】
{context_text}

【问题事件】
事件 #{pain_point['event_index']}：用户在“{current_event.get('screen_name') or '未知页面'}”页面进行“{current_event.get('action_type') or '未知动作'}”操作，系统提示“{current_event.get('message_content') or '无'}”。

请简要分析造成该问题的可能原因（一句话）。'''


def rule_based_reasoning(pain_point: Dict) -> str:
    rules = set(pain_point['trigger_rules'])
    if 'action_error' in rules and 'failure_result' in rules:
        return '该问题很可能由关键操作失败触发，可能涉及接口异常、参数校验失败或外部依赖不稳定。'
    if 'stage_blocked' in rules and 'abnormal_duration' in rules:
        return '该节点存在明显等待或卡顿，可能是页面响应慢、网络延迟或流程设计复杂导致。'
    if 'network_bottleneck' in rules:
        return '该节点在整体路径中承担高流量转移但流出效率偏低，可能是流程瓶颈或界面决策点设计不佳。'
    if 'emotion_drop' in rules:
        return '用户情绪在该处明显下滑，可能是提示不清晰、反馈不及时或操作结果不符合预期。'
    return '该问题可能与交互反馈不足、流程阻塞或系统异常有关，需要结合上下文进一步排查。'


def call_openai_compatible(prompt: str, config: AnalysisConfig) -> str:
    if not config.llm_api_key or not config.llm_api_base:
        raise ValueError('未提供 llm_api_key 或 llm_api_base')
    url = config.llm_api_base.rstrip('/') + '/chat/completions'
    headers = {'Authorization': f'Bearer {config.llm_api_key}', 'Content-Type': 'application/json'}
    payload = {
        'model': config.llm_model_name,
        'messages': [{'role': 'user', 'content': prompt}],
        'temperature': 0.2,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    return data['choices'][0]['message']['content'].strip()


def call_local_transformers(prompt: str, config: AnalysisConfig) -> str:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name)
    model = AutoModelForCausalLM.from_pretrained(config.llm_model_name)
    pipe = pipeline('text-generation', model=model, tokenizer=tokenizer)
    outputs = pipe(prompt, max_new_tokens=80, do_sample=False)
    return outputs[0]['generated_text'][len(prompt):].strip() or '未生成有效归因。'


def generate_llm_reports(pain_points: List[Dict], config: AnalysisConfig) -> Dict[str, str]:
    reports = {}
    cache = {}
    for pain_point in pain_points:
        current = next((x for x in pain_point['context_events'] if x.get('event_index') == pain_point['event_index']), {})
        cache_key = (current.get('error_code'), current.get('action_type'), tuple(sorted(pain_point['trigger_rules'])))
        if cache_key in cache:
            reason = cache[cache_key]
        else:
            prompt = build_prompt(pain_point)
            try:
                if config.llm_backend == 'rule_based':
                    reason = rule_based_reasoning(pain_point)
                elif config.llm_backend == 'local_transformers':
                    reason = call_local_transformers(prompt, config)
                elif config.llm_backend in {'openai', 'deepseek'}:
                    reason = call_openai_compatible(prompt, config)
                else:
                    reason = rule_based_reasoning(pain_point)
            except Exception:
                reason = rule_based_reasoning(pain_point)
            cache[cache_key] = reason
        reports[f"{pain_point['session_id']}_{pain_point['event_index']}"] = reason
    return reports


def run_ml_llm_analysis(journeys_with_stage: List[Dict], df_with_node: pd.DataFrame, network_metrics: Dict, config: AnalysisConfig | None = None):
    config = config or AnalysisConfig()
    pain_points = locate_pain_points(journeys_with_stage, df_with_node, network_metrics, config)
    llm_reports = generate_llm_reports(pain_points, config)
    return {'pain_points': pain_points, 'llm_reports': llm_reports}
