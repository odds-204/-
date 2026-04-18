from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
import json
import re
import numpy as np
import pandas as pd


NULL_LIKE = {'', 'null', 'NULL', 'None', 'none', 'NaN', 'nan'}


@dataclass
class IssueCollector:
    issues: List[str] = field(default_factory=list)

    def add(self, message: str) -> None:
        self.issues.append(message)

    def extend(self, messages: Iterable[str]) -> None:
        self.issues.extend(messages)


def normalize_null_value(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, str) and value.strip() in NULL_LIKE:
        return pd.NA
    return value


def coerce_bool(value: Any) -> Optional[bool]:
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {'true', '1', 'yes', 'y'}:
            return True
        if value in {'false', '0', 'no', 'n'}:
            return False
    return None


def parse_datetime_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    for col in columns:
        df[col] = pd.to_datetime(df[col], errors='coerce', utc=True)
    return df


def ensure_utf8(path: str | Path) -> None:
    try:
        Path(path).read_text(encoding='utf-8')
    except UnicodeDecodeError as exc:
        raise UnicodeError('输入文件不是 UTF-8 编码。') from exc


def patternize_screen_name(screen_name: Any) -> Any:
    if screen_name is None or pd.isna(screen_name):
        return screen_name
    value = str(screen_name)
    value = re.sub(r'/\d+', '/{id}', value)
    value = re.sub(r'[0-9a-fA-F]{6,}', '{id}', value)
    return value


def safe_json_dump(data: Dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')


def json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


def to_iso(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    return value
