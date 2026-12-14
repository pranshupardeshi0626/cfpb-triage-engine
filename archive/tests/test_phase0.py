"""Phase 0 tests: repo hygiene, download verification, and serving manifest creation."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pandas as pd
import sklearn


def _load_script_module(script_name: str):
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_verify_export_file_csv_and_zip(tmp_path: Path) -> None:
    dl = _load_script_module("download_data.py")

    df = pd.DataFrame(
        {
            "Date received": ["2026-03-01"],
            "Product": ["Credit card"],
            "Consumer complaint narrative": ["Unauthorized charge on my credit card."],
            "Complaint ID": [123456],
        }
    )
    csv_path = tmp_path / "valid.csv"
    df.to_csv(csv_path, index=False)

    ok, msg = dl.verify_export_file(csv_path, min_bytes=10)
    assert ok is True
    assert "OK" in msg
    assert len(dl.compute_sha256(csv_path)) == 64

    zip_path = tmp_path / "valid.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(csv_path, arcname="valid.csv")
    ok_zip, _ = dl.verify_export_file(zip_path, min_bytes=10)
    assert ok_zip is True

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"Product": ["Credit card"]}).to_csv(bad_csv, index=False)
    ok_bad, msg_bad = dl.verify_export_file(bad_csv, min_bytes=1)
    assert ok_bad is False
    assert "missing required columns" in msg_bad


def test_build_monthly_api_url() -> None:
    dl = _load_script_module("download_data.py")
    spec = dl.MONTHLY_EXPORTS[0]
    url = dl.build_monthly_api_url(spec)
    assert "format=csv" in url
    assert "date_received_min=2026-03-01" in url
    assert "date_received_max=2026-03-31" in url
    assert "no_aggs=true" in url


def test_build_model_manifest_fields() -> None:
    tsm = _load_script_module("train_serving_model.py")
    manifest = tsm.build_model_manifest(
        git_sha="352bb13",
        data_hash="073e4509dd1b",
        metrics={"val_accuracy": 0.8136, "val_macro_f1": 0.7377},
        confidence_threshold=0.70,
        temperature=0.722619,
    )
    assert manifest["git_sha"] == "352bb13"
    assert manifest["data_hash"] == "073e4509dd1b"
    assert manifest["sklearn_version"] == sklearn.__version__
    assert manifest["confidence_threshold"] == 0.70
    assert manifest["temperature"] == 0.722619
    assert manifest["metrics"]["val_macro_f1"] == 0.7377


def test_phase0_hygiene_files_and_python_alignment() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert (repo_root / "LICENSE").exists()
    assert (repo_root / ".dockerignore").exists()

    pyproject = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    ci = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert 'requires-python = ">=3.13"' in pyproject
    assert "python:3.13-slim" in dockerfile
    assert 'python-version: "3.13"' in ci
