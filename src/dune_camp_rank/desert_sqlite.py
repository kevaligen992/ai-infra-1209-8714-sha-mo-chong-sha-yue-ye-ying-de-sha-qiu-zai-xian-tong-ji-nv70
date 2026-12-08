import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS desert_policies (
    policy_id TEXT PRIMARY KEY,
    active_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    comment TEXT NOT NULL,
    updated_utc INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS desert_policy_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    status TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    actor TEXT NOT NULL,
    comment TEXT NOT NULL,
    created_utc INTEGER NOT NULL,
    UNIQUE(policy_id, version)
);

CREATE TABLE IF NOT EXISTS bivouac_audit_chain (
    seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id TEXT NOT NULL UNIQUE,
    timestamp_utc INTEGER NOT NULL,
    convoy_id TEXT NOT NULL,
    policy_version INTEGER NOT NULL,
    config_hash TEXT NOT NULL,
    cache_epoch INTEGER NOT NULL,
    ranked_camp_ids_json TEXT NOT NULL,
    excluded_camp_ids_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);
"""


class ReadOnlyStorageError(RuntimeError):
    """Raised when write operations are attempted in read-only fallback mode."""


class DesertSQLiteStore:
    """SQLite WAL storage gateway with BEGIN IMMEDIATE locking and read-only fallback."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.read_only_fallback = False
        self.fallback_reason = ""
        self._conn: sqlite3.Connection | None = None
        self._open_and_init()

    @property
    def storage_mode(self) -> str:
        return "READ_ONLY_FALLBACK" if self.read_only_fallback else "SQLITE_WAL"

    def _open_and_init(self) -> None:
        try:
            if str(self.db_path) != ":memory:":
                parent = self.db_path.parent
                if parent.exists() and not parent.is_dir():
                    raise NotADirectoryError(f"Parent path is a regular file: {parent}")
                parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=5.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            if str(self.db_path) != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.executescript(SCHEMA_SQL)
            self._conn = conn
        except (OSError, sqlite3.Error) as exc:
            self.read_only_fallback = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            self._conn = None

    @property
    def connection(self) -> sqlite3.Connection:
        if self._conn is None or self.read_only_fallback:
            raise ReadOnlyStorageError(
                f"SQLite store unavailable ({self.fallback_reason or 'read-only fallback'})"
            )
        return self._conn

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        conn = self.connection
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None
