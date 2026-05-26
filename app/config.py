from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = Path(r"C:\Users\mehul\Downloads\Employee Data.xlsx - Employee Data.csv")


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    app_name: str
    dataset_path: Path


def load_settings(dataset_path: str | Path | None = None) -> Settings:
    _load_env_file(PROJECT_ROOT / ".env")
    env_path = Path(dataset_path) if dataset_path else None
    configured_dataset = env_path or Path(os.getenv("EMPLOYEE_DATASET_PATH", DEFAULT_DATASET_PATH))
    app_name = os.getenv("APP_NAME", "Employee Intelligence Backend")
    return Settings(app_name=app_name, dataset_path=configured_dataset)
