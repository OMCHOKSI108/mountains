"""
PostgreSQL connection pool and inference_logs helpers.

Table layout (auto-created on startup):

    inference_logs
    ├── id            UUID PRIMARY KEY
    ├── timestamp     TIMESTAMPTZ DEFAULT now()
    ├── model_name    TEXT
    ├── model_version TEXT
    ├── input_data    JSONB
    ├── output_data   JSONB
    ├── latency_ms    FLOAT
    ├── batch_size    INT
    └── status        TEXT   -- 'success' | 'error'
"""

import json
import asyncpg
from fastapi import FastAPI
from server.config import settings

_pool: asyncpg.Pool | None = None


# ── Lifecycle ──────────────────────────────────────────────────────────────────

async def connect(app: FastAPI) -> None:
    global _pool
    _pool = await asyncpg.create_pool(settings.database_url, min_size=2, max_size=10)
    await _ensure_table()


async def disconnect() -> None:
    if _pool:
        await _pool.close()


async def _ensure_table() -> None:
    async with _pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_logs (
                id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                timestamp     TIMESTAMPTZ NOT NULL DEFAULT now(),
                model_name    TEXT NOT NULL,
                model_version TEXT NOT NULL,
                input_data    JSONB NOT NULL,
                output_data   JSONB,
                latency_ms    FLOAT,
                batch_size    INT NOT NULL DEFAULT 1,
                status        TEXT NOT NULL DEFAULT 'success'
            );
        """)


# ── Write ──────────────────────────────────────────────────────────────────────

async def log_inference(
    *,
    model_name: str,
    model_version: str,
    input_data: list[dict],
    output_data: list[dict] | dict | None,
    latency_ms: float,
    status: str = "success",
) -> None:
    if _pool is None:
        return  # DB not connected; skip silently
    async with _pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO inference_logs
                (model_name, model_version, input_data, output_data, latency_ms, batch_size, status)
            VALUES ($1, $2, $3::jsonb, $4::jsonb, $5, $6, $7)
            """,
            model_name,
            model_version,
            json.dumps(input_data),
            json.dumps(output_data),
            latency_ms,
            len(input_data),
            status,
        )


# ── Read (for /logs endpoint) ──────────────────────────────────────────────────

async def fetch_logs(model_name: str | None = None, limit: int = 100) -> list[dict]:
    if _pool is None:
        return []
    async with _pool.acquire() as conn:
        if model_name:
            rows = await conn.fetch(
                "SELECT * FROM inference_logs WHERE model_name=$1 ORDER BY timestamp DESC LIMIT $2",
                model_name, limit,
            )
        else:
            rows = await conn.fetch(
                "SELECT * FROM inference_logs ORDER BY timestamp DESC LIMIT $1", limit
            )
        return [dict(r) for r in rows]
