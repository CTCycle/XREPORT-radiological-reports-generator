from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from xreport_shared.repositories.database import Database, get_database


###############################################################################
class RepositorySupport:
    """Shared database primitives for independent persistence repositories."""

    # -------------------------------------------------------------------------
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or get_database()

    # -------------------------------------------------------------------------
    @staticmethod
    def _parse_json(value: Any, default: Any = None) -> Any:
        if value is None:
            return default
        if isinstance(value, (dict, list)):
            return value
        if isinstance(value, str) and value.strip():
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                return default
            return decoded if isinstance(decoded, (dict, list)) else default
        return default

    # -------------------------------------------------------------------------
    @staticmethod
    def _now_utc() -> datetime:
        return datetime.now(timezone.utc)

    # -------------------------------------------------------------------------
    @staticmethod
    def _coerce_datetime(value: Any) -> datetime:
        if isinstance(value, datetime):
            return (
                value
                if value.tzinfo is not None
                else value.replace(tzinfo=timezone.utc)
            )
        if isinstance(value, str) and value.strip():
            parsed = datetime.fromisoformat(value.strip())
            return (
                parsed
                if parsed.tzinfo is not None
                else parsed.replace(tzinfo=timezone.utc)
            )
        return RepositorySupport._now_utc()

    # -------------------------------------------------------------------------
    @staticmethod
    def _format_datetime(value: Any) -> str | None:
        if isinstance(value, datetime):
            return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(value, str):
            return value
        return None

    # -------------------------------------------------------------------------
    def validate_required_columns(
        self,
        dataset: pd.DataFrame,
        required_columns: list[str],
        table_name: str,
        operation: str,
    ) -> None:
        missing = [
            column for column in required_columns if column not in dataset.columns
        ]
        if missing:
            raise ValueError(
                f"Missing required columns for {table_name} {operation}: {', '.join(missing)}"
            )

    # -------------------------------------------------------------------------
    def _session(self) -> Session:
        return self.database.session()
