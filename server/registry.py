"""
Auto-discovery of models and their YAML doc metadata.

Discovery rules
---------------
- Scans  models/<AlgoName>/*.{joblib,pkl,pickle}
- Pairs each artifact with  docs/<stem>.yaml  when present
- model_name  = the file stem  (e.g. linear_regression_churn_pipeline_v1)
- model_key   = AlgoName/stem  (unique, used in API routes)
- Lazy-loads the pipeline on first predict; keeps it in memory afterwards

Schema resolution order (input):
  1. server/schemas/<model_name>/input.py  → InputSchema   (manual override)
  2. YAML expected_input.shape_or_columns  → auto-generated Pydantic model
  3. None                                  → raw dict passed to pipeline
"""

import importlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import yaml

from server.config import settings
from server.schema_builder import build_input_schema, build_output_schema
from server.constants.service_constants import (
    MODEL_ARTIFACT_EXTENSIONS,
    DOC_EXTENSION,
    INPUT_SCHEMA_MODULE,
    OUTPUT_SCHEMA_MODULE,
    INPUT_SCHEMA_CLASS,
    OUTPUT_SCHEMA_CLASS,
    VERSION_PATTERN,
    VERSION_UNKNOWN,
)


@dataclass
class ModelEntry:
    key: str            # e.g. "LinearRegression/linear_regression_churn_pipeline_v1"
    name: str           # file stem
    algo: str           # parent folder name
    version: str        # taken from YAML or defaults to "unknown"
    artifact_path: Path
    doc: dict = field(default_factory=dict)
    _pipeline: object = field(default=None, repr=False, compare=False)

    # ── lazy load ──────────────────────────────────────────────────────────────
    def pipeline(self):
        if self._pipeline is None:
            self._pipeline = joblib.load(self.artifact_path)
        return self._pipeline

    # ── schema resolution ─────────────────────────────────────────────────────
    def input_schema(self) -> type | None:
        """
        Resolution order:
          1. server/schemas/<model_name>/input.py  (manual override)
          2. Auto-generated from YAML expected_input.shape_or_columns
          3. None → raw dict forwarded to pipeline
        """
        override = _load_schema_class(self.name, INPUT_SCHEMA_MODULE, INPUT_SCHEMA_CLASS)
        if override is not None:
            return override
        return build_input_schema(self.name, self.doc)

    def output_schema(self) -> type | None:
        """
        Resolution order:
          1. server/schemas/<model_name>/output.py  (manual override)
          2. Auto-generated generic output schema from schema_builder
        """
        override = _load_schema_class(self.name, OUTPUT_SCHEMA_MODULE, OUTPUT_SCHEMA_CLASS)
        if override is not None:
            return override
        return build_output_schema(self.name, self.doc)

    # ── feature list from YAML ─────────────────────────────────────────────────
    def feature_names(self) -> list[str]:
        cols = self.doc.get("models", [{}])[0].get("expected_input", {}).get("shape_or_columns", [])
        return [c["name"] for c in cols if isinstance(c, dict)]


# ── Internal helpers ──────────────────────────────────────────────────────────

def _load_schema_class(model_name: str, module: str, class_name: str):
    """Try  server.schemas.<model_name>.<module>.<class_name>, return None on miss."""
    mod_path = f"server.schemas.{model_name}.{module}"
    try:
        mod = importlib.import_module(mod_path)
        return getattr(mod, class_name, None)
    except ModuleNotFoundError:
        return None


def _load_doc(stem: str) -> dict:
    yaml_path = settings.docs_dir / f"{stem}{DOC_EXTENSION}"
    if yaml_path.exists():
        with yaml_path.open() as fh:
            return yaml.safe_load(fh) or {}
    return {}


def _version_from_doc(doc: dict) -> str:
    models = doc.get("models", [])
    if models:
        name = models[0].get("model_name", "")
        m = re.search(VERSION_PATTERN, name)
        if m:
            return f"v{m.group(1)}"
    return VERSION_UNKNOWN


# ── Registry ──────────────────────────────────────────────────────────────────

class ModelRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, ModelEntry] = {}

    def discover(self) -> None:
        """Scan models_dir and populate the registry."""
        self._entries.clear()
        root = settings.models_dir
        if not root.exists():
            return
        for algo_dir in sorted(root.iterdir()):
            if not algo_dir.is_dir():
                continue
            for artifact in sorted(algo_dir.iterdir()):
                if artifact.suffix not in MODEL_ARTIFACT_EXTENSIONS:
                    continue
                stem = artifact.stem
                doc = _load_doc(stem)
                entry = ModelEntry(
                    key=f"{algo_dir.name}/{stem}",
                    name=stem,
                    algo=algo_dir.name,
                    version=_version_from_doc(doc),
                    artifact_path=artifact,
                    doc=doc,
                )
                self._entries[entry.key] = entry

    # ── public API ────────────────────────────────────────────────────────────

    def all(self) -> list[ModelEntry]:
        return list(self._entries.values())

    def get(self, key: str) -> ModelEntry | None:
        return self._entries.get(key)

    def find_by_name(self, name: str) -> ModelEntry | None:
        """Return first entry whose stem matches `name` (shortcut for single-algo setups)."""
        for e in self._entries.values():
            if e.name == name:
                return e
        return None


registry = ModelRegistry()
