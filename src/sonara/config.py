"""Read settings from environment variables (loaded from .env when present).

An empty variable counts as unset: its default is used.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _raw(name: str) -> str | None:
  value = os.getenv(name, "").strip()
  return value or None


def env_str(name: str, default: str) -> str:
  return _raw(name) or default


def env_required(name: str) -> str:
  value = _raw(name)
  if value is None:
    raise RuntimeError(f"Missing environment variable: {name}")
  return value


def env_int(name: str, default: int) -> int:
  value = _raw(name)
  return default if value is None else int(float(value))


def env_float(name: str, default: float) -> float:
  value = _raw(name)
  return default if value is None else float(value)


def env_fraction(name: str, default: float) -> float:
  """A ratio in (0, 1]. Values above 1 are read as percentages."""
  value = env_float(name, default)
  if value > 1.0:
    value /= 100.0
  if not 0.0 < value <= 1.0:
    raise ValueError(f"{name} must be between 0 and 1 (or 0-100), got {value}")
  return value


def env_bool(name: str, default: bool) -> bool:
  value = _raw(name)
  if value is None:
    return default
  if value.lower() in ("1", "true", "yes", "y", "on"):
    return True
  if value.lower() in ("0", "false", "no", "n", "off"):
    return False
  raise ValueError(f"{name} must be a boolean, got {value}")


def gcp_project_id() -> str | None:
  return os.getenv("GCP_PROJECT_ID") or os.getenv("GCP_PROJECT")
