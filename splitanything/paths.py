"""Where large runtime files live. Kept outside the source tree (and outside OneDrive)."""
import os
from pathlib import Path


def data_dir() -> Path:
    root = os.environ.get("SPLITANYTHING_HOME")
    path = Path(root) if root else Path.home() / "SplitAnything-runtime"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    path = data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def jobs_dir() -> Path:
    path = data_dir() / "projects"
    path.mkdir(parents=True, exist_ok=True)
    return path


def web_dir() -> Path:
    return Path(__file__).resolve().parent / "web"
