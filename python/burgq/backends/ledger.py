"""Durable SQLite WAL job ledger and cost-budget circuit breakers for cloud QPU execution."""

from __future__ import annotations

import dataclasses
import datetime
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from burgq.errors import HardwareCapabilityError

T = TypeVar("T")


@dataclasses.dataclass
class CostBudget:
    """Hard spending/quota guardrails preventing runaway cloud QPU training loops."""

    max_shots_per_run: int | None = None
    max_jobs_per_run: int | None = None
    max_estimated_usd: float | None = None
    usd_per_1k_shots: float = 0.0
    used_shots: int = 0
    used_jobs: int = 0

    def check_and_consume(self, shots: int, jobs: int = 1) -> None:
        next_shots = self.used_shots + int(shots)
        next_jobs = self.used_jobs + int(jobs)
        if self.max_shots_per_run is not None and next_shots > self.max_shots_per_run:
            raise HardwareCapabilityError(
                f"CostBudget exceeded: requested {next_shots} total shots > max_shots_per_run ({self.max_shots_per_run})"
            )
        if self.max_jobs_per_run is not None and next_jobs > self.max_jobs_per_run:
            raise HardwareCapabilityError(
                f"CostBudget exceeded: requested {next_jobs} total jobs > max_jobs_per_run ({self.max_jobs_per_run})"
            )
        est_usd = (next_shots / 1000.0) * self.usd_per_1k_shots
        if self.max_estimated_usd is not None and est_usd > self.max_estimated_usd:
            raise HardwareCapabilityError(
                f"CostBudget exceeded: estimated ${est_usd:.2f} > max_estimated_usd (${self.max_estimated_usd:.2f})"
            )
        self.used_shots = next_shots
        self.used_jobs = next_jobs


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay_s: float = 0.25,
) -> T:
    """Retry transient cloud submission failures with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            time.sleep(base_delay_s * (2**attempt))
    assert last_exc is not None
    raise last_exc


class JobLedger:
    """Durable SQLite (WAL mode) ledger tracking submitted cloud QPU jobs across restarts."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else (Path.home() / ".burgq" / "jobs.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qpu_jobs (
                    job_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    target TEXT NOT NULL,
                    circuit_name TEXT NOT NULL,
                    shots INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    result_json TEXT,
                    error_text TEXT
                )
                """
            )

    def record_submitted(
        self,
        job_id: str,
        provider: str,
        target: str,
        circuit_name: str,
        shots: int,
    ) -> None:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO qpu_jobs
                (job_id, provider, target, circuit_name, shots, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, 'SUBMITTED', ?, ?)
                """,
                (str(job_id), provider, target, circuit_name, int(shots), now, now),
            )

    def record_completed(self, job_id: str, result_payload: Any) -> None:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE qpu_jobs SET status='COMPLETED', updated_at=?, result_json=? WHERE job_id=?",
                (now, json.dumps(result_payload), str(job_id)),
            )

    def record_failed(self, job_id: str, error_text: str) -> None:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE qpu_jobs SET status='FAILED', updated_at=?, error_text=? WHERE job_id=?",
                (now, str(error_text), str(job_id)),
            )

    def mark_cancelled(self, job_id: str) -> bool:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE qpu_jobs SET status='CANCELLED', updated_at=? WHERE job_id=?",
                (now, str(job_id)),
            )
            return cur.rowcount > 0

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM qpu_jobs WHERE job_id=?", (str(job_id),)).fetchone()
            return dict(row) if row is not None else None

    def list_jobs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM qpu_jobs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]


__all__ = ["CostBudget", "JobLedger", "retry_with_backoff"]
