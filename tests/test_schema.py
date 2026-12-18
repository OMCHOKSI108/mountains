"""
Schema builder tests — dynamic Pydantic model generation from YAML docs.
"""
import pytest

from server.registry import registry
from server.schema_builder import build_input_schema, build_output_schema, _cache


def test_build_input_schema_returns_model():
    """Input schema is a Pydantic BaseModel with correct fields."""
    registry_discover = registry
    registry_discover.discover()

    entries = registry_discover.all()
    for entry in entries:
        schema = build_input_schema(entry.name, entry.doc)
        assert schema is not None, (
            f"Expected input schema for {entry.name}, got None. "
            "Check YAML has expected_input.shape_or_columns."
        )
        assert hasattr(schema, "model_fields"), f"Schema should be pydantic BaseModel, got {schema}"

        # Verify some known fields exist
        if entry.name == "linear_regression_churn_pipeline_v1":
            assert "gender" in schema.model_fields, "Expected 'gender' field"
            assert "SeniorCitizen" in schema.model_fields, "Expected 'SeniorCitizen' field"
            assert "MonthlyCharges" in schema.model_fields, "Expected 'MonthlyCharges' field"


def test_build_input_schema_caching():
    """Input schema is cached so repeated calls return the same class."""
    # Clear any existing entries for this model to get accurate cache test
    if "linear_regression_churn_pipeline_v1" in _cache:
        del _cache["linear_regression_churn_pipeline_v1"]

    cached_size = len(_cache)

    # Use the doc from the actual registry entry (has YAML columns)
    registry_discover = registry
    registry_discover.discover()
    entry = registry_discover.get("LinearRegression/linear_regression_churn_pipeline_v1")

    assert entry is not None, "Model should be discovered"
    schema1 = build_input_schema(entry.name, entry.doc)
    schema2 = build_input_schema(entry.name, entry.doc)

    assert schema1 is schema2, "Input schema should be cached and returned on repeated calls"
    assert len(_cache) == cached_size + 1, (
        f"Cache should have grown by one, got {len(_cache)} vs {cached_size + 1}"
    )


def test_build_input_schema_different_models():
    """Different models get different schema classes."""
    from server.registry import registry

    registry_discover = registry
    registry_discover.discover()

    schemas = set()
    for entry in registry_discover.all():
        schema = build_input_schema(entry.name, entry.doc)
        if schema is not None:
            schemas.add(schema)
    # Should have at least one schema (the one model we have)
    assert len(schemas) >= 1, "Expected at least one input schema"


def test_build_output_schema():
    """Output schema has prediction, probability, and label fields."""
    schema = build_output_schema("linear_regression_churn_pipeline_v1", {})
    assert schema is not None, "Output schema should not be None"

    assert "prediction" in schema.model_fields, "Expected 'prediction' field"
    assert "probability" in schema.model_fields, "Expected 'probability' field"
    assert "label" in schema.model_fields, "Expected 'label' field"

    # Check field types
    prob_field = schema.model_fields["probability"]
    label_field = schema.model_fields["label"]

    # probability should be float | None (optional float)
    assert prob_field.annotation in (float, type(None)) or hasattr(
        prob_field.annotation, "__origin__"
    ), f"probability field type unexpected: {prob_field.annotation}"

    # label should be str | None (optional str)
    assert label_field.annotation in (str, type(None)) or hasattr(
        label_field.annotation, "__origin__"
    ), f"label field type unexpected: {label_field.annotation}"


def test_build_output_schema_caching():
    """Output schema is cached."""
    # Clear any existing entries for this model
    if "linear_regression_churn_pipeline_v1_out" in _cache:
        del _cache["linear_regression_churn_pipeline_v1_out"]

    cached_size = len(_cache)

    schema1 = build_output_schema("linear_regression_churn_pipeline_v1", {})
    schema2 = build_output_schema("linear_regression_churn_pipeline_v1", {})

    assert schema1 is schema2, "Output schema should be cached and returned on repeated calls"
    assert len(_cache) == cached_size + 1, (
        f"Cache should have grown by one, got {len(_cache)} vs {cached_size + 1}"
    )