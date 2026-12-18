# hey_ai — Generalized ML Model Serving Platform

A FastAPI server that auto-discovers and serves any scikit-learn model with zero boilerplate.  
Drop a model artifact + a YAML doc → instant REST API with input validation, batch inference, and PostgreSQL inference logging for retraining.

---

## Project Structure

```
hey_ai/
├── models/
│   └── <AlgoName>/                  # one folder per algorithm family
│       └── <model_name>.joblib      # serialized scikit-learn pipeline
├── docs/
│   └── <model_name>.yaml            # model metadata + input schema
├── notebooks/
│   └── <AlgoName>/                  # training notebooks
├── server/
│   ├── main.py                      # FastAPI app + ALL routes
│   ├── config.py                    # settings via pydantic-settings (.env)
│   ├── db.py                        # PostgreSQL pool + inference_logs table
│   ├── registry.py                  # auto-discovery of models
│   ├── schema_builder.py            # builds Pydantic schemas from YAML
│   ├── constants/
│   │   └── service_constants.py     # artifact extensions, naming conventions
│   ├── schemas/
│   │   └── <model_name>/
│   │       ├── input.py             # optional strict Pydantic override
│   │       └── output.py            # optional strict output schema
│   ├── .env.example                 # copy to .env and fill in values
│   └── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and set up the environment

```bash
git clone https://github.com/OMCHOKSI108/mountains.git
cd hey_ai

# create virtualenv with uv (recommended)
uv venv .venv
source .venv/bin/activate
uv pip install -r server/requirements.txt
```

### 2. Configure environment

```bash
cp server/.env.example server/.env
```

Edit `server/.env`:

```env
DATABASE_URL=postgresql://postgres:password@localhost:5432/hey_ai
HOST=0.0.0.0
PORT=8000
```

### 3. Create the database

```bash
sudo -u postgres psql -c "CREATE DATABASE hey_ai;"
```

The `inference_logs` table is created automatically on first startup.

### 4. Start the server

```bash
# reads HOST and PORT from server/.env
python -m server.main

# or via uvicorn directly
uvicorn server.main:app --reload \
  --host $(grep HOST server/.env | cut -d= -f2) \
  --port $(grep PORT server/.env | cut -d= -f2)
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/health` | Health check |
| `GET` | `/models` | List all auto-discovered models |
| `GET` | `/models/{algo}/{model_name}/info` | Model metadata from YAML |
| `POST` | `/predict/{algo}/{model_name}` | Single prediction |
| `POST` | `/predict/{algo}/{model_name}/batch` | Batch prediction |
| `GET` | `/logs` | Inference log (retraining feed) |

### Single predict — example

```bash
curl -X POST http://localhost:8000/predict/LinearRegression/linear_regression_churn_pipeline_v1 \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 1, "PhoneService": "No",
    "MultipleLines": "No phone service", "InternetService": "DSL",
    "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "MonthlyCharges": 29.85, "TotalCharges": 29.85
  }'
```

Response:
```json
{
  "model": "LinearRegression/linear_regression_churn_pipeline_v1",
  "latency_ms": 12.4,
  "prediction": 1,
  "probability": 0.7823,
  "label": "Churn"
}
```

---

## Adding a New Model (Zero Code)

1. Train your model and save it:
   ```python
   import joblib
   joblib.dump(pipeline, "models/MyAlgo/my_model_v1.joblib")
   ```

2. Create `docs/my_model_v1.yaml` with `expected_input.shape_or_columns` — the server builds the Pydantic schema automatically from this.

3. Restart the server. The model is live at `/predict/MyAlgo/my_model_v1`.

For strict typed validation, optionally add `server/schemas/my_model_v1/input.py` with a class named `InputSchema(BaseModel)`.

---

## Inference Logging (Retraining Feed)

Every prediction is logged to PostgreSQL:

```sql
SELECT * FROM inference_logs
WHERE model_name = 'linear_regression_churn_pipeline_v1'
ORDER BY timestamp DESC
LIMIT 100;
```

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `timestamp` | TIMESTAMPTZ | When the prediction was made |
| `model_name` | TEXT | Model stem name |
| `model_version` | TEXT | Version parsed from filename |
| `input_data` | JSONB | Raw feature input |
| `output_data` | JSONB | Prediction output |
| `latency_ms` | FLOAT | Inference time |
| `batch_size` | INT | Number of rows in request |
| `status` | TEXT | `success` or `error` |

---

## Current Models

| Model | Algorithm | Dataset | ROC-AUC | Accuracy |
|-------|-----------|---------|---------|----------|
| `linear_regression_churn_pipeline_v1` | RandomForestClassifier | IBM Telco Churn | 0.841 | 0.796 |

---

## Contributors

| Name | Role |
|------|------|
| [OMCHOKSI108](https://github.com/OMCHOKSI108) | Project owner |
| [Kiro](https://kiro.ai) | AI pair programmer — server architecture, generalization, DB integration |
# comment
