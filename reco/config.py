import json
import os
from dataclasses import dataclass
from typing import Dict, Any


@dataclass(frozen=True)
class AppConfig:
    secret_key: str
    auth_users: Dict[str, str]
    max_upload_mb: int


@dataclass(frozen=True)
class DataConfig:
    data_dir: str
    air_data_csv: str
    ocean_data_csv: str
    air_model_path: str
    ocean_model_path: str


@dataclass(frozen=True)
class CleaningConfig:
    rename_columns: Dict[str, str]
    drop_columns: list
    date_columns: list
    route_column: str
    direct_column: str


@dataclass(frozen=True)
class AirflowConfig:
    postgres_conn_id: str
    output_path: str


@dataclass(frozen=True)
class Config:
    app: AppConfig
    data: DataConfig
    cleaning: CleaningConfig
    airflow: AirflowConfig


def _read_config_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_config(path: str | None = None) -> Config:
    config_path = path or os.getenv("RECO_CONFIG_PATH", "config.json")
    raw = _read_config_file(config_path)

    app = raw.get("app", {})
    data = raw.get("data", {})
    cleaning = raw.get("cleaning", {})
    airflow = raw.get("airflow", {})

    return Config(
        app=AppConfig(
            secret_key=app.get("secret_key", "change-me"),
            auth_users=app.get("auth_users", {}),
            max_upload_mb=int(app.get("max_upload_mb", 50)),
        ),
        data=DataConfig(
            data_dir=data.get("data_dir", "data_models"),
            air_data_csv=data.get("air_data_csv", "air_ready_fritz_data.csv"),
            ocean_data_csv=data.get("ocean_data_csv", "ocean_ready_fritz_data.csv"),
            air_model_path=data.get("air_model_path", "air_ready_fritz_model.h5"),
            ocean_model_path=data.get("ocean_model_path", "ocean_ready_fritz_model.h5"),
        ),
        cleaning=CleaningConfig(
            rename_columns=cleaning.get("rename_columns", {}),
            drop_columns=cleaning.get("drop_columns", []),
            date_columns=cleaning.get("date_columns", []),
            route_column=cleaning.get("route_column", "ROUTES"),
            direct_column=cleaning.get("direct_column", "DIRECT"),
        ),
        airflow=AirflowConfig(
            postgres_conn_id=airflow.get("postgres_conn_id", "shipments_db"),
            output_path=airflow.get("output_path", "data/processed/shipments.parquet"),
        ),
    )
