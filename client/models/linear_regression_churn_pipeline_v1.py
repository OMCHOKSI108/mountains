"""
Model page: linear_regression_churn_pipeline_v1
------------------------------------------------
Called from app.py when the user clicks the model card.
To add a new model: copy this file, rename it, update FIELDS and API_KEY.
"""

import streamlit as st
import requests

# ── Config ─────────────────────────────────────────────────────────────────────
API_KEY   = "LinearRegression/linear_regression_churn_pipeline_v1"
API_BASE  = st.session_state.get("api_base", "http://localhost:8000")

# ── Field definitions ──────────────────────────────────────────────────────────
# type: "select" | "slider" | "number"
# For "select"  → provide "options" list
# For "slider"  → provide "min", "max", "step", "default"
# For "number"  → provide "default"

FIELDS = [
    # ── Categorical (dropdowns) ───────────────────────────────────────────────
    {"name": "gender",          "type": "select",  "label": "Gender",
     "options": ["Female", "Male"],                "default": "Female"},

    {"name": "SeniorCitizen",   "type": "select",  "label": "Senior Citizen",
     "options": [0, 1],                            "default": 0,
     "format": lambda v: "Yes" if v else "No"},

    {"name": "Partner",         "type": "select",  "label": "Partner",
     "options": ["Yes", "No"],                     "default": "Yes"},

    {"name": "Dependents",      "type": "select",  "label": "Dependents",
     "options": ["Yes", "No"],                     "default": "No"},

    {"name": "PhoneService",    "type": "select",  "label": "Phone Service",
     "options": ["Yes", "No"],                     "default": "No"},

    {"name": "MultipleLines",   "type": "select",  "label": "Multiple Lines",
     "options": ["No phone service", "Yes", "No"], "default": "No phone service"},

    {"name": "InternetService", "type": "select",  "label": "Internet Service",
     "options": ["DSL", "Fiber optic", "No"],      "default": "DSL"},

    {"name": "OnlineSecurity",  "type": "select",  "label": "Online Security",
     "options": ["No internet service", "Yes", "No"], "default": "No"},

    {"name": "OnlineBackup",    "type": "select",  "label": "Online Backup",
     "options": ["No internet service", "Yes", "No"], "default": "Yes"},

    {"name": "DeviceProtection","type": "select",  "label": "Device Protection",
     "options": ["No internet service", "Yes", "No"], "default": "No"},

    {"name": "TechSupport",     "type": "select",  "label": "Tech Support",
     "options": ["No internet service", "Yes", "No"], "default": "No"},

    {"name": "StreamingTV",     "type": "select",  "label": "Streaming TV",
     "options": ["No internet service", "Yes", "No"], "default": "No"},

    {"name": "StreamingMovies", "type": "select",  "label": "Streaming Movies",
     "options": ["No internet service", "Yes", "No"], "default": "No"},

    {"name": "Contract",        "type": "select",  "label": "Contract",
     "options": ["Month-to-month", "One year", "Two year"], "default": "Month-to-month"},

    {"name": "PaperlessBilling","type": "select",  "label": "Paperless Billing",
     "options": ["Yes", "No"],                     "default": "Yes"},

    # ── Numeric sliders ───────────────────────────────────────────────────────
    {"name": "tenure",          "type": "slider",  "label": "Tenure (months)",
     "min": 0, "max": 72, "step": 1,               "default": 1},

    {"name": "MonthlyCharges",  "type": "slider",  "label": "Monthly Charges ($)",
     "min": 18.0, "max": 120.0, "step": 0.5,       "default": 29.85},

    {"name": "TotalCharges",    "type": "slider",  "label": "Total Charges ($)",
     "min": 0.0, "max": 9000.0, "step": 10.0,      "default": 29.85},
]


# ── Render ─────────────────────────────────────────────────────────────────────

def render():
    st.button("← Back to Dashboard", on_click=lambda: st.session_state.update(page="dashboard"))
    st.title("📊 Telco Customer Churn Prediction")
    st.caption("RandomForestClassifier · ROC-AUC 0.841 · Accuracy 0.796")
    st.divider()

    # Split into two columns
    col_left, col_right = st.columns([1, 1], gap="large")
    inputs = {}

    left_fields  = FIELDS[:9]
    right_fields = FIELDS[9:]

    with col_left:
        st.subheader("Customer Profile")
        for f in left_fields:
            inputs[f["name"]] = _render_field(f)

    with col_right:
        st.subheader("Services & Billing")
        for f in right_fields:
            inputs[f["name"]] = _render_field(f)

    st.divider()
    if st.button("🔍 Predict Churn", use_container_width=True, type="primary"):
        _run_prediction(inputs)


def _render_field(f: dict):
    if f["type"] == "select":
        opts = f["options"]
        default_idx = opts.index(f["default"]) if f["default"] in opts else 0
        return st.selectbox(f["label"], opts, index=default_idx)
    elif f["type"] == "slider":
        return st.slider(
            f["label"],
            min_value=f["min"], max_value=f["max"],
            value=f["default"], step=f["step"],
        )
    else:
        return st.number_input(f["label"], value=f["default"])


def _run_prediction(inputs: dict):
    url = f"{API_BASE}/predict/{API_KEY}"
    with st.spinner("Running inference..."):
        try:
            resp = requests.post(url, json=inputs, timeout=10)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            st.error(f"Request failed: {e}")
            return

    prob  = data.get("probability", data.get("churn_probability", 0))
    label = data.get("label", "Unknown")
    pred  = data.get("prediction", data.get("churn", -1))

    st.divider()
    res_col, prob_col, lat_col = st.columns(3)

    with res_col:
        color = "🔴" if pred == 1 else "🟢"
        st.metric("Prediction", f"{color} {label}")
    with prob_col:
        st.metric("Churn Probability", f"{prob:.1%}")
    with lat_col:
        st.metric("Latency", f"{data.get('latency_ms', 0):.1f} ms")

    st.progress(float(prob), text=f"Churn risk: {prob:.1%}")
