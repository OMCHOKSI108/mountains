# ── Model artifact extensions ──────────────────────────────────────────────────
# Supported file extensions for model artifacts during auto-discovery.
# Add new extensions here if support for more formats is needed.
MODEL_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset({".joblib", ".pkl", ".pickle"})

# ── YAML doc extension ─────────────────────────────────────────────────────────
DOC_EXTENSION: str = ".yaml"

# ── Schema module / class names ────────────────────────────────────────────────
# Convention: server/schemas/<model_name>/input.py  must expose InputSchema
#             server/schemas/<model_name>/output.py must expose OutputSchema
INPUT_SCHEMA_MODULE: str = "input"
OUTPUT_SCHEMA_MODULE: str = "output"
INPUT_SCHEMA_CLASS: str = "InputSchema"
OUTPUT_SCHEMA_CLASS: str = "OutputSchema"

# ── Inference log statuses ─────────────────────────────────────────────────────
LOG_STATUS_SUCCESS: str = "success"
LOG_STATUS_ERROR: str = "error"

# ── Predict threshold ──────────────────────────────────────────────────────────
DEFAULT_PREDICT_THRESHOLD: float = 0.5

# ── Version regex ──────────────────────────────────────────────────────────────
# Matches trailing _v<N> in a model filename to extract the version string.
VERSION_PATTERN: str = r"_v(\d+)"
VERSION_UNKNOWN: str = "unknown"
