"""Tests for final test evaluation guard flag."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_evaluate_test_refuses_without_confirm_flag() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": "src"}
    res = subprocess.run(
        [sys.executable, "scripts/evaluate_test.py", "--config", "configs/config.yaml"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "REFUSING TO RUN TEST EVALUATION" in (res.stdout + res.stderr)


def test_evaluate_test_requires_reason_for_repeated_run() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    audit_path = repo_root / "reports" / "test_eval_audit.log"
    if not audit_path.exists() or "status=COMPLETED" not in audit_path.read_text(encoding="utf-8"):
        return
    env = {**os.environ, "PYTHONPATH": "src"}
    res = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_test.py",
            "--config",
            "configs/config.yaml",
            "--confirm-final-test",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 3
    assert "REFUSING REPEATED TEST EVALUATION" in (res.stdout + res.stderr)
