"""Structured audit logging to terminal by default; optional file path from config."""

from __future__ import annotations

import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from .config import SETTINGS

_RECENT: deque[dict[str, Any]] = deque(maxlen=500)


def recent_events(limit: int = 100) -> list[dict[str, Any]]:
    """Most recent audit records (newest last), for the /audit endpoint."""
    return list(_RECENT)[-max(1, min(limit, 500)):]


def audit(event: str, **fields: Any) -> None:
    record = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": event,
        "release": "0.20.0",
        **fields,
    }
    _RECENT.append(record)
    line = json.dumps(record, sort_keys=True, default=str)
    if SETTINGS.log_path:
        path = Path(SETTINGS.log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    else:
        print(line, file=sys.stderr)
