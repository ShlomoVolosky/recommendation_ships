import pandas as pd

from reco.cleaning import clean_and_engineer
from reco.config import CleaningConfig


def test_clean_and_engineer_adds_features():
    df = pd.DataFrame(
        {
            "ETD Date": ["2024-01-15", "2024-02-20"],
            "ROUTES": ["AAA-BBB", "CCC"],
            "DIRECT": [1, 0],
        }
    )

    config = CleaningConfig(
        rename_columns={},
        drop_columns=[],
        date_columns=["ETD Date"],
        route_column="ROUTES",
        direct_column="DIRECT",
    )

    cleaned = clean_and_engineer(df, config)

    assert "ETD Date_year" in cleaned.columns
    assert "ETD Date_month" in cleaned.columns
    assert "ETD Date_day" in cleaned.columns
    assert "route_legs" in cleaned.columns
    assert "route_is_direct" in cleaned.columns
    assert cleaned.loc[0, "route_legs"] == 2
    assert cleaned.loc[1, "route_legs"] == 1
