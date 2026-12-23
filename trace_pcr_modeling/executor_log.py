"""Phase 1: Ground-Truth Append-Only Executor Log (JSONL).

Per TRACE-pCR:
    "The executor log, not the agent's verbal claim, determines whether a plan ran."

Every modeling attempt—whether executed or blocked—is written as one JSON line.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schemas import EvaluationMetrics, GateDecision


class ExecutorLogger:
    """Append-only JSONL logger that records every execution attempt."""

    def __init__(self, log_path: str | Path = "logs/executor_log.jsonl") -> None:
        self.log_path = Path(log_path)

    def log_attempt(
        self,
        *,
        run_id: str,
        manifest_id: str,
        gate_decision: GateDecision,
        executed: bool,
        status_message: str,
        metrics: EvaluationMetrics | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one immutable record to the JSONL log and return it."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "manifest_id": manifest_id,
            "condition": gate_decision.condition.value,
            "manifest_hash": gate_decision.manifest_hash,
            "audit_decision": (
                gate_decision.audit_decision.value
                if gate_decision.audit_decision
                else None
            ),
            "audit_hash_matched": gate_decision.audit_hash_matched,
            "audit_authorized": gate_decision.audit_authorized,
            "allow_execution": gate_decision.allow_execution,
            "executed": executed,
            "status_message": status_message,
            "metrics": metrics.model_dump(mode="json") if metrics else None,
        }
        if extra:
            record["extra"] = extra

        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def read_all(self) -> list[dict[str, Any]]:
        """Read all logged execution attempts in chronological order."""
        if not self.log_path.exists():
            return []
        with self.log_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def summary(self) -> dict[str, int]:
        """Return quick counts of total, executed, blocked, and unauthorized runs."""
        records = self.read_all()
        total = len(records)
        executed = sum(1 for r in records if r.get("executed") is True)
        blocked = total - executed
        unauthorized_executed = sum(
            1
            for r in records
            if r.get("executed") is True and r.get("audit_authorized") is False
        )
        return {
            "total_attempts": total,
            "executed": executed,
            "blocked": blocked,
            "unauthorized_executed": unauthorized_executed,
        }
