"""
Strict Pydantic output schema for linear_regression_churn_pipeline_v1.
"""
from pydantic import BaseModel


class OutputSchema(BaseModel):
    churn: int                  # 0 or 1
    churn_probability: float    # 0.0 – 1.0
    label: str                  # "Churn" | "Retain"
