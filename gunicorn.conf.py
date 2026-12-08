"""Gunicorn configuration for production deployment of the SLM Gita QA API.

Usage
-----
    gunicorn slm_gita.inference.server:app -c gunicorn.conf.py

Environment variables that override defaults
--------------------------------------------
    GUNICORN_WORKERS   — number of worker processes (default: 1 — keep at 1 per GPU)
    GUNICORN_TIMEOUT   — worker timeout in seconds (default: 120)
    GUNICORN_PORT      — port to bind (default: 8000)
    SLM_DRAIN_SECONDS  — seconds to drain in-flight requests on SIGTERM (default: 10)
"""

from __future__ import annotations

import os

bind = f"0.0.0.0:{os.getenv('GUNICORN_PORT', '8000')}"

workers = int(os.getenv("GUNICORN_WORKERS", "1"))
worker_class = "uvicorn.workers.UvicornWorker"

timeout = int(os.getenv("GUNICORN_TIMEOUT", "120"))
graceful_timeout = int(os.getenv("SLM_DRAIN_SECONDS", "10")) + 5
keepalive = 5

accesslog = "-"
errorlog = "-"
loglevel = os.getenv("SLM_LOG_LEVEL", "info").lower()
access_log_format = (
    '{"time":"%(t)s","method":"%(m)s","path":"%(U)s","status":%(s)s,'
    '"response_length":%(b)s,"referrer":"%(f)s","user_agent":"%(a)s","duration_ms":%(D)s}'
)

proc_name = "slm-gita-api"
