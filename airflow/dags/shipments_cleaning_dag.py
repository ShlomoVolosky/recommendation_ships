import os
import tempfile
from datetime import timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.utils.dates import days_ago
import pandas as pd

from reco.cleaning import clean_and_engineer
from reco.config import load_config


def extract_from_db(**context) -> str:
    config = load_config()
    hook = PostgresHook(postgres_conn_id=config.airflow.postgres_conn_id)
    query = os.getenv("SHIPMENTS_QUERY", "SELECT * FROM shipments")
    df = hook.get_pandas_df(query)

    raw_path = Path(tempfile.gettempdir()) / "shipments_raw.parquet"
    df.to_parquet(raw_path, index=False)
    return str(raw_path)


def clean_and_store(raw_path: str, **context) -> str:
    config = load_config()
    df = pd.read_parquet(raw_path)
    cleaned = clean_and_engineer(df, config.cleaning)

    output_path = Path(config.airflow.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_path, index=False)
    return str(output_path)


default_args = {
    "owner": "reco",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


with DAG(
    dag_id="shipments_cleaning_pipeline",
    description="Extract shipments from DB and run cleaning/feature engineering",
    schedule_interval="@daily",
    start_date=days_ago(1),
    catchup=False,
    default_args=default_args,
) as dag:
    extract_task = PythonOperator(
        task_id="extract_from_db",
        python_callable=extract_from_db,
    )

    clean_task = PythonOperator(
        task_id="clean_and_store",
        python_callable=clean_and_store,
        op_args=[extract_task.output],
    )

    extract_task >> clean_task
