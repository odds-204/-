from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import random
import uuid
import pandas as pd


FIELDS = [
    'user_id', 'session_id', 'session_start', 'session_end', 'channel', 'device_type', 'platform', 'event_index',
    'event_id', 'event_start', 'event_end', 'screen_name', 'context_name', 'action_type', 'target_name',
    'target_type', 'success_flag', 'error_code', 'message_content', 'emotion_score'
]

CHANNELS = ['organic', 'social', 'email', 'ads', 'referral']
DEVICES = ['mobile', 'desktop']
PLATFORMS = ['web', 'app']


def uid(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def event_emotion(action_type: str, success: bool | None) -> float:
    if action_type == 'error' or success is False:
        return round(random.uniform(-0.8, -0.3), 3)
    return round(random.uniform(0.2, 0.8), 3)


def create_event(session_meta, event_index, start, duration, screen_name, context_name, action_type, target_name=None, target_type=None, success_flag=None, error_code=None, message_content=None):
    end = start + timedelta(seconds=duration)
    return {
        **session_meta,
        'event_index': event_index,
        'event_id': uid('E'),
        'event_start': iso(start),
        'event_end': iso(end),
        'screen_name': screen_name,
        'context_name': context_name,
        'action_type': action_type,
        'target_name': target_name,
        'target_type': target_type,
        'success_flag': success_flag,
        'error_code': error_code,
        'message_content': message_content,
        'emotion_score': event_emotion(action_type, success_flag),
    }, end


def build_session(scenario: str) -> list[dict]:
    session_id = uid('S')
    user_id = uid('U')
    session_start = datetime.now(timezone.utc) - timedelta(days=random.randint(1, 30), seconds=random.randint(0, 86400))
    session_meta = {
        'user_id': user_id,
        'session_id': session_id,
        'session_start': iso(session_start),
        'session_end': None,
        'channel': random.choice(CHANNELS),
        'device_type': random.choice(DEVICES),
        'platform': random.choice(PLATFORMS),
    }
    rows = []
    current = session_start
    i = 1

    if scenario == 'ecommerce':
        branch = random.random()
        steps = [
            ('/home', None, 'view'),
            ('/search', 'search_input', 'input'),
            ('/search', 'search_results', 'navigate'),
            (f'/product/{random.randint(100,999)}', 'product_detail', 'view'),
        ]
        if branch < 0.10:
            steps += [('/home', 'session_exit', 'exit')]
        elif branch < 0.40:
            steps += [(f'/product/{random.randint(100,999)}', 'product_detail', 'navigate'), ('/home', 'session_exit', 'exit')]
        elif branch < 0.60:
            steps += [('/cart', 'add_to_cart', 'interact'), ('/cart', 'view_cart', 'view'), ('/home', 'session_exit', 'exit')]
        else:
            steps += [('/cart', 'add_to_cart', 'interact'), ('/checkout', 'checkout_form', 'input'), ('/checkout', 'payment_confirmation', 'submit')]
            if random.random() < 0.15:
                steps += [('/checkout', 'payment_confirmation', 'error'), ('/checkout', 'retry_payment', 'interact')]
                if random.random() < 0.5:
                    steps += [('/checkout', 'payment_confirmation', 'submit'), ('/complete', 'order_complete', 'complete')]
                else:
                    steps += [('/home', 'session_exit', 'exit')]
            else:
                steps += [('/complete', 'order_complete', 'complete')]
    elif scenario == 'saas':
        steps = [
            ('/login', 'login_form', 'input'),
            ('/login', 'login_submit', 'submit'),
            ('/dashboard', 'dashboard', 'view'),
            ('/project/new', 'create_project', 'input'),
            ('/project/new', 'save_project', 'submit'),
        ]
        if random.random() < 0.35:
            steps += [('/project/settings', 'config_params', 'input')]
        if random.random() < 0.30:
            steps += [('/project/collab', 'invite_member', 'interact')]
        if random.random() < 0.25:
            steps += [('/reports', 'export_report', 'interact')]
        if random.random() < 0.12:
            steps += [('/deploy', 'deploy_service', 'submit'), ('/deploy', 'server_error', 'error'), ('/dashboard', 'session_exit', 'exit')]
        else:
            steps += [('/deploy', 'deploy_service', 'submit'), ('/results', 'view_result', 'complete')]
    else:
        steps = [
            ('/courses', 'course_square', 'view'),
            (f'/course/{random.randint(10,99)}', 'course_detail', 'view'),
            ('/video', 'watch_video', 'interact'),
        ]
        if random.random() < 0.4:
            steps += [('/video', 'pause_video', 'wait'), ('/video', 'resume_video', 'interact')]
        if random.random() < 0.3:
            steps += [('/discussion', 'discussion_post', 'input')]
        steps += [('/quiz', 'start_quiz', 'input')]
        if random.random() < 0.18:
            steps += [('/quiz', 'quiz_submit', 'submit'), ('/quiz', 'quiz_timeout', 'error'), ('/course', 'session_exit', 'exit')]
        else:
            steps += [('/quiz', 'quiz_submit', 'submit'), ('/certificate', 'course_complete', 'complete')]

    for screen_name, context_name, action_type in steps:
        duration = random.randint(1, 120)
        success_flag = None
        error_code = None
        message_content = None
        target_name = None
        target_type = None
        if action_type == 'error':
            error_code = random.choice(['timeout', 'server_error', 'CARD_DECLINED'])
            message_content = random.choice(['操作失败，请重试', '支付失败，请重试', '请求超时'])
            success_flag = False
        elif action_type in {'submit', 'complete'}:
            success_flag = True
        event, current = create_event(session_meta, i, current, duration, screen_name, context_name, action_type, target_name, target_type, success_flag, error_code, message_content)
        rows.append(event)
        current = current + timedelta(seconds=random.randint(1, 40))
        i += 1

    session_end = current + timedelta(seconds=random.randint(1, 60))
    for row in rows:
        row['session_end'] = iso(session_end)
    return rows


def generate_dataset(scenario: str, n_sessions: int) -> pd.DataFrame:
    rows = []
    for _ in range(n_sessions):
        rows.extend(build_session(scenario))
    return pd.DataFrame(rows, columns=FIELDS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='data')
    parser.add_argument('--sessions-min', type=int, default=100)
    parser.add_argument('--sessions-max', type=int, default=200)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    for name in ['ecommerce', 'saas', 'education']:
        n = random.randint(args.sessions_min, args.sessions_max)
        df = generate_dataset(name, n)
        df.to_csv(out_dir / f'{name}_journeys.csv', index=False, encoding='utf-8')
        print(f'generated {name}: {len(df)} rows')

if __name__ == '__main__':
    main()
