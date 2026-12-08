"""Local MLflow experiment tracking helpers (git commit, data hash, params, artifacts)."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from complaints.utils.logging import get_logger

logger = get_logger(__name__)


def get_git_commit(repo_root: Path) -> str:
    """Return short git commit SHA if inside a git repository, else 'nogit'."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


@contextmanager
def start_mlflow_run(
    experiment_name: str,
    run_name: str,
    repo_root: Path,
    tags: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Start a local MLflow run and log standard reproducibility metadata."""
    import mlflow

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"file:///{(repo_root / 'mlruns').as_posix()}")
    # Normalize relative file:./mlruns to absolute inside repo_root
    if tracking_uri == "file:./mlruns":
        tracking_uri = f"file:///{(repo_root / 'mlruns').as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("git_commit", get_git_commit(repo_root))
        if tags:
            for k, v in tags.items():
                mlflow.set_tag(k, str(v))
        yield mlflow, run
