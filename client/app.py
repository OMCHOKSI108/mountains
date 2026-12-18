"""
app.py — hey_ai Frontend Dashboard
------------------------------------
Entry point.  Run with:  streamlit run client/app.py

Dashboard shows one card per registered model.
Clicking a card loads the model-specific page from client/models/<name>.py.

To add a new model:
  1. Create client/models/<model_name>.py with a render() function.
  2. Add an entry to MODEL_REGISTRY below — that's it.
"""

import importlib
import requests
import streamlit as st

st.set_page_config(
    page_title="hey_ai · Model Hub",
    page_icon="🤖",
    layout="wide",
)

# ── Model registry ─────────────────────────────────────────────────────────────
# Add new models here. Each entry maps a display card to a client/models/*.py file.
MODEL_REGISTRY = [
    {
        "key":         "LinearRegression/linear_regression_churn_pipeline_v1",
        "display":     "Linear Regression",
        "description": "Telco Customer Churn · RandomForest · ROC-AUC 0.841",
        "module":      "models.linear_regression_churn_pipeline_v1",
        "icon":        "📈",
        "metrics":     {"Accuracy": "79.6%", "ROC-AUC": "0.841"},
    },
    # ── Add more models here ──────────────────────────────────────────────────
    # {
    #     "key":         "XGBoost/xgboost_churn_v1",
    #     "display":     "XGBoost",
    #     "description": "Telco Churn v2 · XGBoost",
    #     "module":      "models.xgboost_churn_v1",
    #     "icon":        "🚀",
    #     "metrics":     {"Accuracy": "82%", "ROC-AUC": "0.87"},
    # },
]

# ── Session state defaults ─────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "dashboard"
if "active_model" not in st.session_state:
    st.session_state.active_model = None
if "api_base" not in st.session_state:
    st.session_state.api_base = "http://localhost:8001"


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 hey_ai")
    st.caption("Generalized ML Model Hub")
    st.divider()
    st.session_state.api_base = st.text_input(
        "API Base URL", value=st.session_state.api_base
    )
    if st.button("🏠 Dashboard"):
        st.session_state.page = "dashboard"
        st.session_state.active_model = None
    st.divider()
    # Quick server health check
    try:
        r = requests.get(f"{st.session_state.api_base}/health", timeout=2)
        if r.status_code == 200:
            st.success("Server online")
        else:
            st.warning("Server error")
    except Exception:
        st.error("Server offline")


# ── Dashboard ──────────────────────────────────────────────────────────────────
def _render_dashboard():
    st.title("🤖 hey_ai Model Hub")
    st.caption("Click a model card to open its prediction interface.")
    st.divider()

    cols = st.columns(3, gap="large")
    for i, model in enumerate(MODEL_REGISTRY):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"### {model['icon']} {model['display']}")
                st.caption(model["description"])
                for metric_name, metric_val in model["metrics"].items():
                    st.metric(metric_name, metric_val)
                if st.button("Open →", key=model["key"], use_container_width=True):
                    st.session_state.page = "model"
                    st.session_state.active_model = model["module"]
                    st.rerun()


# ── Model page ─────────────────────────────────────────────────────────────────
def _render_model_page():
    module_path = st.session_state.active_model
    if not module_path:
        st.session_state.page = "dashboard"
        st.rerun()
        return
    try:
        # Import relative to client/ — works because streamlit run sets cwd to client/
        mod = importlib.import_module(module_path)
        mod.render()
    except ModuleNotFoundError as e:
        st.error(f"Model page not found: {e}")
        st.session_state.page = "dashboard"


# ── Router ─────────────────────────────────────────────────────────────────────
if st.session_state.page == "dashboard":
    _render_dashboard()
else:
    _render_model_page()
