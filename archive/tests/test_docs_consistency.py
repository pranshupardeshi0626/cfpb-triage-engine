"""Phase 1 tests: verify README.md and docs/MODEL_CARD.md tables stay synced with reports/."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_docs_tables_match_reports() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": "src"}
    res = subprocess.run(
        [sys.executable, "scripts/build_report_tables.py", "--check"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"docs-check failed:\n{res.stdout}\n{res.stderr}"


def test_docs_check_detects_stale_table(tmp_path: Path) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "build_report_tables", repo_root / "scripts" / "build_report_tables.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bad_readme = (repo_root / "README.md").read_text(encoding="utf-8").replace("0.7496", "0.9999")
    replaced = mod._replace_marker_block(
        bad_readme,
        "TEST_SUMMARY",
        mod._format_val_vs_test_table(mod._load_core_summaries(repo_root / "reports")),
    )
    assert replaced != bad_readme
