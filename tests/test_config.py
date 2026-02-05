import json

from reco.config import load_config


def test_load_config_from_path(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "app": {"secret_key": "test", "auth_users": {"a": "b"}, "max_upload_mb": 10},
                "data": {"data_dir": "data"},
                "cleaning": {"date_columns": ["ETD Date"]},
                "airflow": {"postgres_conn_id": "test_conn", "output_path": "out.parquet"},
            }
        )
    )

    config = load_config(str(config_path))
    assert config.app.secret_key == "test"
    assert config.app.auth_users["a"] == "b"
    assert config.app.max_upload_mb == 10
    assert config.data.data_dir == "data"
    assert config.cleaning.date_columns == ["ETD Date"]
    assert config.airflow.postgres_conn_id == "test_conn"
