"""Validated local-prototype configuration. Secrets come only from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

RELEASE_VERSION = "0.20.0"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_BLOCKED_LICENSE_TOKENS = ("NONCOMMERCIAL", "RESEARCH_ONLY", "NO_EXPORT", "PROPRIETARY", "CONFIDENTIAL")
PROFILES = ("A", "B", "C")
# Deployment profiles:
#   A - individual researcher: local, offline, no token required.
#   B - research team: token required even on localhost, shared data dir,
#       persistent experiment store.
#   C - institutional foundation: token + audit log required, highest rate limit.
PROFILE_RATE_LIMITS = {"A": 120, "B": 600, "C": 1200}


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    max_file_bytes: int
    max_rows: int
    max_exposure_lots: int
    api_token: str | None
    log_path: str | None
    simulation_only: bool
    blocked_license_tokens: tuple[str, ...]
    profile: str = "A"
    data_dir: str = "./aurora_data"

    @property
    def is_local(self) -> bool:
        return self.host in LOCAL_HOSTS

    @property
    def remote_requires_token(self) -> bool:
        return not self.is_local

    @property
    def requires_token(self) -> bool:
        return self.remote_requires_token or self.profile in ("B", "C")

    @property
    def experiment_db_path(self) -> str:
        return os.path.join(self.data_dir, "experiments.sqlite")

    @property
    def rate_limit_per_minute(self) -> int:
        return PROFILE_RATE_LIMITS.get(self.profile, 120)


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not lo <= value <= hi:
        raise ValueError(f"{name} must be in [{lo},{hi}]")
    return value


def load_settings() -> Settings:
    host = os.environ.get("AURORA_HOST", "127.0.0.1")
    port = _env_int("AURORA_PORT", 8000, 1, 65535)
    max_file_bytes = _env_int("AURORA_MAX_FILE_BYTES", 50_000_000, 1_000, 500_000_000)
    max_rows = _env_int("AURORA_MAX_ROWS", 200_000, 1, 2_000_000)
    max_exposure_lots = _env_int("AURORA_MAX_EXPOSURE_LOTS", 1_000, 1, 1_000_000)
    api_token = os.environ.get("AURORA_API_TOKEN") or None
    log_path = os.environ.get("AURORA_LOG_PATH") or None
    simulation_only = os.environ.get("AURORA_SIMULATION_ONLY", "1") not in {"0", "false", "False"}
    blocked = tuple(t.strip().upper() for t in os.environ.get("AURORA_BLOCKED_LICENSE_TOKENS", ",".join(DEFAULT_BLOCKED_LICENSE_TOKENS)).split(",") if t.strip())
    profile = os.environ.get("AURORA_PROFILE", "A").strip().upper()
    if profile not in PROFILES:
        raise ValueError(f"AURORA_PROFILE must be one of {PROFILES}")
    data_dir = os.environ.get("AURORA_DATA_DIR", "./aurora_data")
    if not simulation_only:
        raise ValueError("AURORA_SIMULATION_ONLY cannot be disabled in this prototype")
    if host not in LOCAL_HOSTS and not api_token:
        raise ValueError("remote AURORA_HOST requires AURORA_API_TOKEN")
    if profile in ("B", "C") and not api_token:
        raise ValueError(f"deployment profile {profile} requires AURORA_API_TOKEN")
    if profile == "C" and not log_path:
        raise ValueError("deployment profile C requires AURORA_LOG_PATH for auditability")
    return Settings(host, port, max_file_bytes, max_rows, max_exposure_lots, api_token, log_path,
                    simulation_only, blocked, profile, data_dir)


SETTINGS = load_settings()
