from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.schemas import EGRAVReport


def _get_conn() -> sqlite3.Connection:
    db_path = Path(settings.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                llm_provider TEXT NOT NULL,
                llm_model TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_report(report: EGRAVReport) -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO runs (run_id, topic, created_at, status, llm_provider, llm_model, report_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status=excluded.status,
                report_json=excluded.report_json
            """,
            (
                report.run_id,
                report.topic,
                report.created_at,
                report.status,
                report.llm_provider,
                report.llm_model,
                report.model_dump_json(),
            ),
        )
        conn.commit()


def get_report(run_id: str) -> Optional[EGRAVReport]:
    with _get_conn() as conn:
        row = conn.execute("SELECT report_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        return EGRAVReport.model_validate_json(row["report_json"])


def list_runs(limit: int = 30) -> List[Dict[str, Any]]:
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT run_id, topic, created_at, status, llm_provider, llm_model, report_json
            FROM runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            data = json.loads(row["report_json"])
            validated = data.get("validated_gaps", [])
            results.append(
                {
                    "run_id": row["run_id"],
                    "topic": row["topic"],
                    "created_at": row["created_at"],
                    "status": row["status"],
                    "llm_provider": row["llm_provider"],
                    "llm_model": row["llm_model"],
                    "papers_count": len(data.get("papers", [])),
                    "gaps_count": len(validated),
                    "status_counts": _count_statuses(validated),
                }
            )
        return results


def delete_run(run_id: str) -> bool:
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        conn.commit()
        return cur.rowcount > 0


def _count_statuses(validated_gaps: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {
        "Already Addressed": 0,
        "Partially Addressed": 0,
        "Potentially Unexplored": 0,
        "Insufficient Evidence": 0,
    }
    for g in validated_gaps:
        st = g.get("status")
        if st in counts:
            counts[st] += 1
    return counts
