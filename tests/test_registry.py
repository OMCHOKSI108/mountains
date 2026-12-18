"""
Registry tests — model auto-discovery, metadata, schema resolution.
"""
import pytest

from server.registry import registry


def test_registry_discover():
    """Models are auto-discovered from disk."""
    registry.discover()
    entries = registry.all()
    assert len(entries) >= 1, "Expected at least one model to be discovered"


def test_registry_entry_has_required_fields():
    """Each entry has the expected dataclass fields."""
    registry.discover()
    entries = registry.all()
    for entry in entries:
        assert hasattr(entry, "key"), "Entry missing 'key'"
        assert hasattr(entry, "name"), "Entry missing 'name'"
        assert hasattr(entry, "algo"), "Entry missing 'algo'"
        assert hasattr(entry, "version"), "Entry missing 'version'"
        assert hasattr(entry, "artifact_path"), "Entry missing 'artifact_path'"
        assert hasattr(entry, "feature_names"), "Entry missing 'feature_names'"


def test_registry_entry_key_format():
    """Entry key follows algo/stem format."""
    registry.discover()
    entries = registry.all()
    for entry in entries:
        parts = entry.key.split("/")
        assert len(parts) == 2, f"Key '{entry.key}' should be 'algo/name', got {parts}"
        assert parts[0] == entry.algo, f"Algo mismatch: {parts[0]} != {entry.algo}"


def test_registry_feature_names():
    """Feature names are extracted from YAML doc."""
    registry.discover()
    entries = registry.all()
    for entry in entries:
        features = entry.feature_names()
        assert isinstance(features, list), f"feature_names() should return list, got {type(features)}"
        assert len(features) > 0, f"Expected at least one feature, got {features}"


def test_registry_input_schema():
    """Input schema is resolved (either override or auto-generated)."""
    registry.discover()
    entries = registry.all()
    for entry in entries:
        schema = entry.input_schema()
        # Schema should be a Pydantic BaseModel or None
        assert schema is None or hasattr(schema, "model_fields"), (
            f"Input schema should be Pydantic BaseModel or None, got {schema}"
        )


def test_registry_output_schema():
    """Output schema is resolved."""
    registry.discover()
    entries = registry.all()
    for entry in entries:
        schema = entry.output_schema()
        assert schema is not None, f"Output schema should not be None for {entry.key}"
        assert hasattr(schema, "model_fields"), (
            f"Output schema should be Pydantic BaseModel, got {schema}"
        )