from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterator

import pandas as pd
import sqlalchemy
from sqlalchemy import event, insert
from sqlalchemy.orm import Session, sessionmaker

from xreport_shared.configurations import DatabaseSettings
from xreport_shared.repositories.database.utils import normalize_postgres_engine
from xreport_shared.repositories.database.schema import application_schema


###############################################################################
@dataclass(frozen=True)
class DatabaseConnectionSnapshot:
    engine: sqlalchemy.Engine
    session: sessionmaker[Session]
    db_path: Path | None
    insert_batch_size: int
    settings: DatabaseSettings


###############################################################################
class Database:
    """Shared SQLAlchemy database implementation for SQLite and PostgreSQL."""

    # -------------------------------------------------------------------------
    def __init__(self, settings: DatabaseSettings) -> None:
        self.db_path: Path | None = None
        self.settings = settings
        self.insert_batch_size = settings.insert_batch_size
        if settings.backend == "sqlite":
            if settings.sqlite_path is None:
                raise ValueError("SQLite database path is required")
            self.db_path = settings.sqlite_path
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.engine = sqlalchemy.create_engine(
                f"sqlite:///{self.db_path}", future=True, pool_pre_ping=True
            )
            event.listen(self.engine, "connect", self._configure_sqlite)
        else:
            if not settings.host or not settings.database_name or not settings.username:
                raise ValueError("PostgreSQL host, database, and username are required")
            scheme = normalize_postgres_engine(settings.engine)
            username = sqlalchemy.engine.URL.create(
                scheme,
                username=settings.username,
                password=settings.password or "",
                host=settings.host,
                port=settings.port or 5432,
                database=settings.database_name,
            )
            connect_args: dict[str, Any] = {"connect_timeout": settings.connect_timeout}
            if settings.ssl:
                connect_args["sslmode"] = "require"
                if settings.ssl_ca:
                    connect_args["sslrootcert"] = settings.ssl_ca
            self.engine = sqlalchemy.create_engine(
                username, future=True, pool_pre_ping=True, connect_args=connect_args
            )
        self.session = sessionmaker(
            bind=self.engine, future=True, expire_on_commit=False
        )

    # -------------------------------------------------------------------------
    def replace_connection(self, candidate: Database) -> DatabaseConnectionSnapshot:
        """Adopt a validated connection while preserving this shared facade."""
        previous = DatabaseConnectionSnapshot(
            engine=self.engine,
            session=self.session,
            db_path=self.db_path,
            insert_batch_size=self.insert_batch_size,
            settings=self.settings,
        )
        self.engine = candidate.engine
        self.session = candidate.session
        self.db_path = candidate.db_path
        self.insert_batch_size = candidate.insert_batch_size
        self.settings = candidate.settings
        return previous

    # -------------------------------------------------------------------------
    def restore_connection(self, previous: DatabaseConnectionSnapshot) -> None:
        candidate_engine = self.engine
        self.engine = previous.engine
        self.session = previous.session
        self.db_path = previous.db_path
        self.insert_batch_size = previous.insert_batch_size
        self.settings = previous.settings
        candidate_engine.dispose()

    # -------------------------------------------------------------------------
    @staticmethod
    def dispose_snapshot(snapshot: DatabaseConnectionSnapshot) -> None:
        snapshot.engine.dispose()

    # -------------------------------------------------------------------------
    @staticmethod
    def _configure_sqlite(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            # Install the busy handler before database-wide pragmas so a
            # concurrent migration can finish instead of failing WAL setup.
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.execute("PRAGMA foreign_keys=ON")
            deadline = time.monotonic() + 30.0
            while True:
                try:
                    cursor.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            cursor.execute("PRAGMA synchronous=NORMAL")
        finally:
            cursor.close()

    # -------------------------------------------------------------------------
    @contextmanager
    def read_session(self) -> Iterator[Session]:
        session = self.session()
        try:
            yield session
        finally:
            session.close()

    # -------------------------------------------------------------------------
    @contextmanager
    def transaction(self) -> Iterator[Session]:
        session = self.session()
        try:
            with session.begin():
                yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # -------------------------------------------------------------------------
    def get_table_class(self, table_name: str) -> Any:
        for mapper in application_schema().base.registry.mappers:
            if mapper.local_table.name == table_name:
                return mapper.class_
        raise ValueError(f"No table class found for name {table_name}")

    # -------------------------------------------------------------------------
    def insert_into_database(self, df: pd.DataFrame, table_name: str) -> None:
        table_cls = self.get_table_class(table_name)
        records = df.to_dict(orient="records")
        with self.transaction() as session:
            for start in range(0, len(records), self.insert_batch_size):
                batch = records[start : start + self.insert_batch_size]
                session.execute(insert(table_cls.__table__), batch)
