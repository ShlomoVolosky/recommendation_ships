## Recommendation + Shipments Pipeline

This project provides:
- A Flask web app for chat-based analysis of uploaded shipment files.
- A recommendation model wrapper for air/sea shipping companies.
- A batch cleaning/feature engineering pipeline.
- An Airflow DAG for DB-based extraction and processing.

## Structure
- `app.py` Flask app entry point
- `templates/index.html` UI template
- `reco/` shared app + pipeline logic
- `data_models.py` recommendation model utilities
- `scripts/run_cleaning.py` batch cleaning CLI
- `airflow/dags/shipments_cleaning_dag.py` Airflow pipeline
- `config.json` runtime configuration
- `tests/` pytest suite
- `Fritz feature extraction - Tamar Birentzweig.ipynb` legacy notebook

## Setup
1. Create a virtual environment and install dependencies.
2. Update `config.json` (especially `app.secret_key` and `app.auth_users`).
3. Set `RECO_CONFIG_PATH` if `config.json` is elsewhere.

## Run the web app
```
python app.py
```
Open `http://127.0.0.1:5000`.

## Batch cleaning (local)
```
python scripts/run_cleaning.py --input path/to/input.csv --output data/processed/cleaned.parquet
```

## Airflow
- Configure a Postgres connection matching `airflow.postgres_conn_id` in `config.json`.
- Optional query override:
  - `SHIPMENTS_QUERY="SELECT * FROM shipments"`

## Tests
```
pytest
```

## Notes
- The notebook is kept for reference; the production pipeline lives in `reco/cleaning.py`.
- `config.json` contains credentials; avoid committing secrets in real deployments.
