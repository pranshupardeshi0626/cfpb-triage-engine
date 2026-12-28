"""Start the FastAPI backend next to Streamlit when no backend address is configured.

Hosts such as Streamlit Community Cloud run a single command, so the API is started from here.
Set API_BASE_URL to use a backend that is managed separately.
"""

from __future__ import annotations

import atexit
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from app import api_client

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
START_TIMEOUT_S = 180

_lock = threading.Lock()
_process: subprocess.Popen | None = None
_found_running = False


def _healthy() -> bool:
    try:
        return bool(api_client.health())
    except api_client.ApiError:
        return False


def _free_port() -> int:
    """Return a port the system says is free, so another program can't block the start."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def is_ready() -> bool:
    """Return whether nothing needs to be started."""
    if os.getenv("API_BASE_URL", "").strip():
        return True
    return _found_running if _process is None else _process.poll() is None


def ensure_running(retry: bool = False) -> None:
    """Start the local API unless one is configured or already answering."""
    global _process, _found_running
    with _lock:
        if is_ready() and not retry:
            return
        if os.getenv("API_BASE_URL", "").strip() or _healthy():
            _found_running = True
            return
        if _process is None or _process.poll() is not None:
            port = _free_port()
            command = [sys.executable, "-m", "uvicorn", "app.api:app"]
            command += ["--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"]
            _process = subprocess.Popen(command, cwd=ROOT)
            atexit.register(_process.terminate)
            api_client.use_local_url(f"http://127.0.0.1:{port}")
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline and _process.poll() is None:
            if _healthy():
                return
            time.sleep(0.3)
        logger.error("The local API did not start (exit code %s)", _process.poll())
