"""
schema_builder.py
-----------------
Reads a model's YAML doc and dynamically creates a Pydantic BaseModel class
for input validation — no hand-written schema files needed.

YAML dtype → Python type mapping
  object / str / string         → str
  int64 / int32 / int / integer → int
  float64 / float32 / float     → float
  bool / boolean                → bool
  (anything else)               → Any

The generated class is cached by model name so it is only built once.
"""

from __future__ import annotations

from typing import Any
import pydantic
from pydantic import ConfigDict


# ── dtype mapping ─────────────────────────────────────────────────────────────

_DTYPE_MAP: dict[str, type] = {
    "object": str,
    "str": str,
    "string": str,
    "int64": int,
    "int32": int,
    "int": int,
    "integer": int,
    "float64": float,
    "float32": float,
    "float": float,
    "bool": bool,
    "boolean": bool,
}

_cache: dict[str, type[pydantic.BaseModel]] = {}


# ── public API ────────────────────────────────────────────────────────────────

def build_input_schema(model_name: str, doc: dict) -> type[pydantic.BaseModel] | None:
    """
    Return a Pydantic model class generated from the YAML doc's
    expected_input.shape_or_columns list.  Returns None if the YAML has no
    column definitions (pipeline will receive raw dict as-is).
    """
    if model_name in _cache:
        return _cache[model_name]

    columns: list[dict] = (
        doc.get("models", [{}])[0]
           .get("expected_input", {})
           .get("shape_or_columns", [])
    )
    if not columns:
        return None

    fields: dict[str, Any] = {}
    examples: dict[str, Any] = {}

    for col in columns:
        if not isinstance(col, dict):
            continue
        name: str = col["name"]
        raw_dtype: str = str(col.get("dtype", "object")).lower()
        py_type: type = _DTYPE_MAP.get(raw_dtype, Any)
        example_val = col.get("example")

        # Cast example to the right Python type so Swagger renders it correctly
        if example_val is not None and py_type is not Any:
            try:
                example_val = py_type(example_val)
            except (ValueError, TypeError):
                pass

        # (field_type, default) — all fields required (no default)
        fields[name] = (py_type, ...)
        if example_val is not None:
            examples[name] = example_val

    # pydantic v2: pass model_config as a ConfigDict, not __config__
    cls = pydantic.create_model(
        f"{model_name}_InputSchema",
        __config__=ConfigDict(json_schema_extra={"example": examples}),
        **fields,
    )
    _cache[model_name] = cls
    return cls


def build_output_schema(model_name: str, doc: dict) -> type[pydantic.BaseModel] | None:
    """
    Build a generic output schema.  Every model gets:
      { prediction, probability?, label? }
    """
    if f"{model_name}_out" in _cache:
        return _cache[f"{model_name}_out"]

    cls = pydantic.create_model(
        f"{model_name}_OutputSchema",
        prediction=(Any, ...),
        probability=(float | None, None),
        label=(str | None, None),
    )
    _cache[f"{model_name}_out"] = cls
    return cls
