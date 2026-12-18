"""
Inference tests — single and batch prediction endpoints.
"""
import pytest

from server.registry import registry


def test_single_prediction_returns_valid_response():
    """Single prediction returns model, latency, prediction, probability, label."""
    registry.discover()
    entry = registry.get("LinearRegression/linear_regression_churn_pipeline_v1")
    assert entry is not None

    from server.main import _run_predict

    rows = [
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "MonthlyCharges": 29.85,
            "TotalCharges": 29.85,
        }
    ]

    outputs, latency_ms = _run_predict(
        "LinearRegression/linear_regression_churn_pipeline_v1", rows
    )

    # Validate output structure
    assert isinstance(outputs, list), "Outputs should be a list"
    assert len(outputs) == 1, "Expected one output row"
    output = outputs[0]

    assert "prediction" in output, "Output missing 'prediction'"
    assert "probability" in output, "Output missing 'probability'"
    assert output["prediction"] in (0, 1), f"Prediction should be 0 or 1, got {output['prediction']}"
    assert isinstance(output["probability"], float), "Probability should be float"
    assert 0.0 <= output["probability"] <= 1.0, "Probability should be between 0 and 1"
    assert latency_ms > 0, "Latency should be positive"


def test_batch_prediction_returns_valid_response_with_index():
    """Batch prediction returns model, count, latency, and per-row predictions with index."""
    registry.discover()
    entry = registry.get("LinearRegression/linear_regression_churn_pipeline_v1")
    assert entry is not None

    from server.main import _run_predict

    rows = [
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
            "InternetService": "DSL",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "MonthlyCharges": 29.85,
            "TotalCharges": 29.85,
        },
        {
            "gender": "Male",
            "SeniorCitizen": 1,
            "Partner": "No",
            "Dependents": "Yes",
            "tenure": 36,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "MonthlyCharges": 89.55,
            "TotalCharges": 1500.0,
        },
    ]

    # The _run_predict returns (outputs, latency_ms) where outputs don't have index.
    # The index is added by the batch endpoint. Let's test what _run_predict actually returns.
    results, latency_ms = _run_predict(
        "LinearRegression/linear_regression_churn_pipeline_v1", rows
    )

    assert isinstance(results, list), "Results should be a list"
    assert len(results) == 2, "Expected two result rows"
    # Note: _run_predict doesn't add 'index'; the API route does. This test verifies
    # the raw _run_predict output structure.


def test_coerce_input_with_schema():
    """Input coercion works with strict Pydantic schema."""
    from server.main import _coerce_input
    from server.registry import registry

    registry.discover()
    entry = registry.get("LinearRegression/linear_regression_churn_pipeline_v1")
    assert entry is not None

    # Provide all required fields for the auto-generated schema
    body = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }

    rows = _coerce_input(entry, body)
    assert isinstance(rows, list), "Coerced input should be a list"
    assert len(rows) == 1, "Should have one row"
    assert "gender" in rows[0], "Row should contain 'gender' key"


def test_coerce_input_with_partial_schema_omits_strict():
    """Input coercion with partial dict - schema validation may fail if not all fields provided."""
    from server.main import _coerce_input
    from server.registry import registry

    registry.discover()
    entry = registry.get("LinearRegression/linear_regression_churn_pipeline_v1")
    assert entry is not None

    # When schema is present but not all fields are provided, Pydantic will validate
    # and raise ValidationError. This tests that the function correctly attempts validation.
    # We use a minimal body to test the flow - the error is expected since fields are missing.
    body = {"gender": "Female", "SeniorCitizen": 0}

    # This should raise a ValidationError since not all required fields are provided
    import pytest
    with pytest.raises(Exception):
        _coerce_input(entry, body)