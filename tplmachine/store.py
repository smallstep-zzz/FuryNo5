"""Local immutable result cache; parameterized SQL and canonical JSON only."""
from __future__ import annotations
import json
import sqlite3
from .io import canonical, digest, InputError
from . import __version__


class ResultStore:
    def __init__(self, path):
        self.connection = sqlite3.connect(path, timeout=10)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        self.connection.commit()

    @staticmethod
    def key(program_hash, profile_hash, strategy, backend="python"):
        return digest({"version": __version__, "program": program_hash, "profile": profile_hash,
                       "strategy": strategy, "backend": backend})

    def get(self, key):
        row = self.connection.execute("SELECT result FROM results WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        encoded = canonical(value)
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO results VALUES (?, ?)", (key, encoded))
            old = self.connection.execute("SELECT result FROM results WHERE key = ?", (key,)).fetchone()[0]
            if old != encoded:
                raise InputError("immutable cache conflict; change implementation version/fingerprint")

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
