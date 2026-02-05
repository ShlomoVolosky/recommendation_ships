from __future__ import annotations

import pandas as pd

from reco.config import CleaningConfig


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]
    return df


def parse_dates(df: pd.DataFrame, date_columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def add_date_parts(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    df = df.copy()
    if date_column in df.columns:
        df[f"{date_column}_year"] = df[date_column].dt.year
        df[f"{date_column}_month"] = df[date_column].dt.month
        df[f"{date_column}_day"] = df[date_column].dt.day
    return df


def add_route_features(df: pd.DataFrame, route_column: str) -> pd.DataFrame:
    df = df.copy()
    if route_column in df.columns:
        route_series = df[route_column].fillna("").astype(str)
        df["route_legs"] = route_series.str.count(r"[-/>]") + 1
        df["route_is_direct"] = df["route_legs"] <= 1
    return df


def clean_shipments(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    df = normalize_columns(df)
    if config.rename_columns:
        df = df.rename(columns=config.rename_columns)
    if config.drop_columns:
        df = df.drop(columns=[col for col in config.drop_columns if col in df.columns])
    df = df.drop_duplicates()
    df = parse_dates(df, config.date_columns)
    return df


def feature_engineer(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    df = df.copy()
    for col in config.date_columns:
        df = add_date_parts(df, col)
    df = add_route_features(df, config.route_column)
    if config.direct_column in df.columns:
        df["route_is_direct"] = df[config.direct_column].fillna(False).astype(bool)
    return df


def clean_and_engineer(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    df = clean_shipments(df, config)
    df = feature_engineer(df, config)
    return df
