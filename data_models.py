from __future__ import annotations

from dataclasses import dataclass

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import tensorflow as tf
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from reco.config import DataConfig

matplotlib.use("agg")
shap.initjs()


@dataclass(frozen=True)
class ModelBundle:
    data: pd.DataFrame
    model: tf.keras.Model
    lookup_loading_country: tf.keras.layers.StringLookup
    lookup_loading_port: tf.keras.layers.StringLookup
    lookup_destination_country: tf.keras.layers.StringLookup
    lookup_destination_port: tf.keras.layers.StringLookup
    lookup_routes: tf.keras.layers.StringLookup
    lookup_shipping_company: tf.keras.layers.StringLookup


def load_model_bundle(transport_type: str, config: DataConfig) -> ModelBundle:
    if transport_type.upper() == "AIR":
        df = pd.read_csv(f"{config.data_dir}/{config.air_data_csv}", low_memory=False)
        tf_model = tf.keras.models.load_model(f"{config.data_dir}/{config.air_model_path}")
    else:
        df = pd.read_csv(f"{config.data_dir}/{config.ocean_data_csv}", low_memory=False)
        tf_model = tf.keras.models.load_model(f"{config.data_dir}/{config.ocean_model_path}")

    df["ROUTES"] = df["ROUTES"].astype(str)
    X = df.drop(columns=["Shipping Company"], axis=1)
    y = df["Shipping Company"]

    lookup_loading_country = tf.keras.layers.StringLookup()
    lookup_loading_country.adapt(X["Loading Country"])

    lookup_loading_port = tf.keras.layers.StringLookup()
    lookup_loading_port.adapt(X["Loading Port"])

    lookup_destination_country = tf.keras.layers.StringLookup()
    lookup_destination_country.adapt(X["Destination Country"])

    lookup_destination_port = tf.keras.layers.StringLookup()
    lookup_destination_port.adapt(X["Destination Port"])

    lookup_routes = tf.keras.layers.StringLookup()
    lookup_routes.adapt(X["ROUTES"])

    lookup_shipping_company = tf.keras.layers.StringLookup()
    lookup_shipping_company.adapt(y)

    return ModelBundle(
        data=df,
        model=tf_model,
        lookup_loading_country=lookup_loading_country,
        lookup_loading_port=lookup_loading_port,
        lookup_destination_country=lookup_destination_country,
        lookup_destination_port=lookup_destination_port,
        lookup_routes=lookup_routes,
        lookup_shipping_company=lookup_shipping_company,
    )


def predict_top_companies(
    bundle: ModelBundle,
    loading_country: str,
    loading_port: str,
    destination_country: str,
    destination_port: str,
    etd_day: int,
    etd_month: int,
    etd_year: int,
    route: str,
    direct: int,
    top_k: int = 5,
) -> pd.DataFrame:
    loading_country_enc = bundle.lookup_loading_country(tf.constant([loading_country]))
    loading_port_enc = bundle.lookup_loading_port(tf.constant([loading_port]))
    destination_country_enc = bundle.lookup_destination_country(tf.constant([destination_country]))
    destination_port_enc = bundle.lookup_destination_port(tf.constant([destination_port]))
    routes_enc = bundle.lookup_routes(tf.constant([route]))

    numerical_features = np.zeros((1, 14))
    numerical_features[0, 13] = direct
    numerical_features[0, 12] = etd_day
    numerical_features[0, 11] = etd_month
    numerical_features[0, 10] = etd_year

    predictions = bundle.model.predict(
        [
            loading_country_enc,
            loading_port_enc,
            destination_country_enc,
            destination_port_enc,
            routes_enc,
            numerical_features,
        ]
    )

    top_indices = np.argsort(predictions[0])[-top_k:][::-1]
    top_classes = [bundle.lookup_shipping_company.get_vocabulary()[idx] for idx in top_indices]
    ratings = ["★★★★★", "★★★★ ", "★★★  ", "★★   ", "★    "][:top_k]

    return pd.DataFrame(
        {
            "Shipping Company": top_classes,
            "Rating": ratings,
        }
    )


def explain_predictions(bundle: ModelBundle, result_df: pd.DataFrame) -> list[tuple[str, plt.Figure]]:
    df2 = bundle.data.copy()
    for col in ["Loading Country", "Loading Port", "Destination Country", "Destination Port", "ROUTES"]:
        le = LabelEncoder()
        df2[col] = le.fit_transform(df2[col])

    le_company = LabelEncoder()
    df2["EncShipComp"] = le_company.fit_transform(df2["Shipping Company"])
    encoded_to_company = dict(zip(df2["EncShipComp"], df2["Shipping Company"]))
    company_to_encoded = {v: k for k, v in encoded_to_company.items()}

    figures: list[tuple[str, plt.Figure]] = []
    for company_name in result_df["Shipping Company"]:
        encoded_label = company_to_encoded[company_name]
        y = (df2["EncShipComp"] == encoded_label).astype(int)
        X = df2.drop(columns=["Shipping Company", "EncShipComp"], axis=1)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        clf = xgb.XGBClassifier()
        clf.fit(X_train, y_train)

        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X)
        feature_names = X.columns

        fig = plt.figure(figsize=(10, 5))
        shap.bar_plot(shap_values[0], feature_names=feature_names, show=False)
        plt.title(f"Top features for {company_name}")
        figures.append((company_name, fig))

    return figures