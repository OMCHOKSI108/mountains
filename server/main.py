"""
main.py — FastAPI app + ALL route registrations.

Every endpoint lives here so the full API surface is visible in one file.
Heavy logic (DB, registry, schema loading) is delegated to focused modules.
"""

import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from server import db, registry as reg
from server.registry import registry


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Discover all models from models/<AlgoName>/
    registry.discover()
    # Connect to PostgreSQL and ensure inference_logs table exists
    await db.connect(app)
    yield
    await db.disconnect()


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Model Serving API",
    description=(
        "Generic model server. Drop a `.joblib` / `.pkl` into `models/<AlgoName>/` "
        "and a matching `.yaml` into `docs/` — the model is auto-discovered on startup. "
        "Add `server/schemas/<model_name>/input.py` for strict Pydantic validation."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Generic inference helpers ──────────────────────────────────────────────────

def _run_predict(model_key: str, raw_rows: list[dict]) -> tuple[list[dict], float]:
    """
    Load model, run predict_proba (or predict), return (output_rows, latency_ms).
    Works for any scikit-learn pipeline.
    """
    entry = registry.get(model_key)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_key}' not found.")

    t0 = time.perf_counter()
    df = pd.DataFrame(raw_rows)
    pipeline = entry.pipeline()

    if hasattr(pipeline, "predict_proba"):
        probas = pipeline.predict_proba(df)[:, 1]
        outputs = [
            {"prediction": int(p >= 0.5), "probability": round(float(p), 4)}
            for p in probas
        ]
    else:
        preds = pipeline.predict(df)
        outputs = [{"prediction": v} for v in preds.tolist()]

    latency_ms = (time.perf_counter() - t0) * 1000
    return outputs, latency_ms


def _coerce_input(entry, body: dict | list[dict]) -> list[dict]:
    """Validate body against strict schema (if present) or pass through as-is."""
    rows = body if isinstance(body, list) else [body]
    schema_cls = entry.input_schema()
    if schema_cls is not None:
        rows = [schema_cls(**r).model_dump() for r in rows]
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "models_loaded": len(registry.all())}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


# ── Model catalogue ────────────────────────────────────────────────────────────

@app.get("/models", tags=["Catalogue"])
def list_models():
    """List every auto-discovered model."""
    return [
        {
            "key": e.key,
            "name": e.name,
            "algo": e.algo,
            "version": e.version,
            "has_strict_schema": e.input_schema() is not None,
            "artifact": str(e.artifact_path.name),
        }
        for e in registry.all()
    ]


@app.get("/models/{algo}/{model_name}/info", tags=["Catalogue"])
def model_info(algo: str, model_name: str):
    """Return YAML doc metadata for a specific model."""
    key = f"{algo}/{model_name}"
    entry = registry.get(key)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model '{key}' not found.")
    return {
        "key": entry.key,
        "version": entry.version,
        "features": entry.feature_names(),
        "doc": entry.doc,
    }


# ── Generic single predict ─────────────────────────────────────────────────────

@app.post("/predict/{algo}/{model_name}", tags=["Inference"])
async def predict(algo: str, model_name: str, body: dict[str, Any]):
    """
    Single-row prediction for any registered model.
    Body is a flat JSON object of feature name → value.
    Uses strict Pydantic schema if server/schemas/<model_name>/input.py exists,
    otherwise passes the dict straight to the pipeline.
    """
    key = f"{algo}/{model_name}"
    entry = registry.get(key)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model '{key}' not found.")
    try:
        rows = _coerce_input(entry, body)
        outputs, latency_ms = _run_predict(key, rows)
        result = outputs[0]
        await db.log_inference(
            model_name=entry.name,
            model_version=entry.version,
            input_data=rows,
            output_data=result,
            latency_ms=latency_ms,
            status="success",
        )
        return {"model": key, "latency_ms": round(latency_ms, 2), **result}
    except HTTPException:
        raise
    except Exception as exc:
        await db.log_inference(
            model_name=model_name,
            model_version="unknown",
            input_data=[body],
            output_data=None,
            latency_ms=0,
            status="error",
        )
        raise HTTPException(status_code=500, detail=str(exc))


# ── Generic batch predict ──────────────────────────────────────────────────────

@app.post("/predict/{algo}/{model_name}/batch", tags=["Inference"])
async def predict_batch(algo: str, model_name: str, body: list[dict[str, Any]]):
    """
    Batch prediction for any registered model.
    Body is a JSON array of feature objects.
    """
    if not body:
        raise HTTPException(status_code=400, detail="Empty batch.")
    key = f"{algo}/{model_name}"
    entry = registry.get(key)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model '{key}' not found.")
    try:
        rows = _coerce_input(entry, body)
        outputs, latency_ms = _run_predict(key, rows)
        results = [{"index": i, **o} for i, o in enumerate(outputs)]
        await db.log_inference(
            model_name=entry.name,
            model_version=entry.version,
            input_data=rows,
            output_data=results,
            latency_ms=latency_ms,
            status="success",
        )
        return {
            "model": key,
            "count": len(results),
            "latency_ms": round(latency_ms, 2),
            "predictions": results,
        }
    except HTTPException:
        raise
    except Exception as exc:
        await db.log_inference(
            model_name=model_name,
            model_version="unknown",
            input_data=body,
            output_data=None,
            latency_ms=0,
            status="error",
        )
        raise HTTPException(status_code=500, detail=str(exc))


# ── Inference logs (retraining feed) ──────────────────────────────────────────

@app.get("/logs", tags=["Logs"])
async def get_logs(
    model_name: str | None = Query(default=None, description="Filter by model name"),
    limit: int = Query(default=100, le=1000),
):
    """Return recent inference logs from PostgreSQL, newest first."""
    rows = await db.fetch_logs(model_name=model_name, limit=limit)
    # asyncpg returns UUID/datetime objects — cast to str for JSON
    for row in rows:
        for k, v in row.items():
            if not isinstance(v, (str, int, float, bool, dict, list, type(None))):
                row[k] = str(v)
    return {"count": len(rows), "logs": rows}


# ── Entrypoint ─────────────────────────────────────────────────────────────────
# Run with:  python -m server.main
# Or:        uvicorn server.main:app --host 0.0.0.0 --port <PORT>

if __name__ == "__main__":
    import uvicorn
    from server.config import settings as _s
    uvicorn.run("server.main:app", host=_s.host, port=_s.port, reload=True)
