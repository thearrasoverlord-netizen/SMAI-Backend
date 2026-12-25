"""In-process uptime heartbeat for SMAI.

This monitor reports process uptime and event-loop heartbeat health. It is not an
external availability probe: a complete process/host outage cannot be reported
by code running inside that same process.
"""
import asyncio
import os
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

INTERVAL_SECONDS = max(15, min(300, int(os.getenv("UPTIME_CHECK_INTERVAL", "60"))))
HISTORY_LIMIT = max(60, min(10000, int(os.getenv("UPTIME_HISTORY_LIMIT", "1440"))))
MAX_EVENT_LOOP_LAG_MS = 5000

_started_at = datetime.now(timezone.utc)
_started_monotonic = time.monotonic()
_history: deque[dict[str, Any]] = deque(maxlen=HISTORY_LIMIT)
_task: asyncio.Task | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record(status: str, scheduler_lag_ms: float) -> dict[str, Any]:
    item = {
        "timestamp": _utc_now(),
        "status": status,
        "scheduler_lag_ms": round(scheduler_lag_ms, 2),
        "process_uptime_seconds": int(time.monotonic() - _started_monotonic),
    }
    _history.append(item)
    return item


async def _run_monitor() -> None:
    loop = asyncio.get_running_loop()
    next_tick = loop.time() + INTERVAL_SECONDS
    while True:
        await asyncio.sleep(max(0, next_tick - loop.time()))
        lag_ms = max(0.0, (loop.time() - next_tick) * 1000)
        status = "ok" if lag_ms < MAX_EVENT_LOOP_LAG_MS else "degraded"
        _record(status, lag_ms)
        next_tick += INTERVAL_SECONDS
        # Avoid a burst of catch-up checks after a long event-loop stall.
        if next_tick < loop.time():
            next_tick = loop.time() + INTERVAL_SECONDS


def start_monitor() -> None:
    global _task
    if _task is None or _task.done():
        _record("ok", 0.0)
        _task = asyncio.create_task(_run_monitor(), name="smai-uptime-monitor")


async def stop_monitor() -> None:
    global _task
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except asyncio.CancelledError:
            pass
        _task = None


def get_uptime_snapshot() -> dict[str, Any]:
    checks = list(_history)
    total = len(checks)
    passed = sum(1 for check in checks if check["status"] == "ok")
    uptime_percentage = round((passed / total) * 100, 3) if total else 100.0
    last_check = checks[-1] if checks else None
    return {
        "service": "SMAI Backend",
        "status": "online" if _task is not None and not _task.done() else "starting",
        "monitor": "in-process-heartbeat",
        "note": (
            "Mide la vida del proceso y el retraso del event loop; "
            "no detecta caídas completas del propio servicio."
        ),
        "started_at": _started_at.isoformat(),
        "process_uptime_seconds": int(time.monotonic() - _started_monotonic),
        "check_interval_seconds": INTERVAL_SECONDS,
        "checks_recorded": total,
        "checks_passed": passed,
        "uptime_percentage_since_monitor_start": uptime_percentage,
        "last_check": last_check,
    }


def get_uptime_history(limit: int = 100) -> list[dict[str, Any]]:
    safe_limit = max(1, min(500, limit))
    return list(_history)[-safe_limit:]
