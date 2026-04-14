from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier


RAINFALL_FOLDER = Path("Rainfall_Dataset")
MODEL_FOLDER = Path("models")
MODEL_FOLDER.mkdir(exist_ok=True)

GROUP_COLS = ["district", "mandal", "village"]
USE_COLS = GROUP_COLS + ["rainfall_mm", "date", "centroid_lat", "centroid_lon"]


def q75(series: pd.Series) -> float:
    return float(series.quantile(0.75))


def q90(series: pd.Series) -> float:
    return float(series.quantile(0.90))


def load_daily_rainfall() -> pd.DataFrame:
    csv_files = sorted(RAINFALL_FOLDER.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAINFALL_FOLDER.resolve()}")

    daily_frames = []
    for csv_path in csv_files:
        df = pd.read_csv(
            csv_path,
            usecols=USE_COLS,
            parse_dates=["date"],
            dtype={
                "district": "string",
                "mandal": "string",
                "village": "string",
                "rainfall_mm": "float32",
                "centroid_lat": "float32",
                "centroid_lon": "float32",
            },
        )
        daily_frames.append(
            df.groupby(GROUP_COLS + ["date"], as_index=False)
            .agg(
                rainfall_mm=("rainfall_mm", "mean"),
                centroid_lat=("centroid_lat", "mean"),
                centroid_lon=("centroid_lon", "mean"),
            )
        )

    daily_df = pd.concat(daily_frames, ignore_index=True)
    daily_df["location_key"] = (
        daily_df["district"].str.strip()
        + " | "
        + daily_df["mandal"].str.strip()
        + " | "
        + daily_df["village"].str.strip()
    )
    daily_df = daily_df.sort_values(["location_key", "date"]).reset_index(drop=True)
    daily_df["month"] = daily_df["date"].dt.month.astype("int8")
    daily_df["day"] = daily_df["date"].dt.day.astype("int8")
    return daily_df


def build_support_tables(daily_df: pd.DataFrame):
    location_categories = daily_df["location_key"].astype("category")
    daily_df["village_code"] = location_categories.cat.codes.astype("int32")

    location_meta = (
        daily_df.groupby(["village_code", "location_key"], as_index=False)
        .agg(
            district=("district", "first"),
            mandal=("mandal", "first"),
            village=("village", "first"),
            centroid_lat=("centroid_lat", "mean"),
            centroid_lon=("centroid_lon", "mean"),
        )
    )

    village_map = {
        location_key: int(code)
        for code, location_key in enumerate(location_categories.cat.categories)
    }

    calendar_profile = (
        daily_df.groupby(["village_code", "month", "day"], as_index=False)
        .agg(
            avg_rainfall=("rainfall_mm", "mean"),
            median_rainfall=("rainfall_mm", "median"),
            p75_rainfall=("rainfall_mm", q75),
            p90_rainfall=("rainfall_mm", q90),
            max_rainfall=("rainfall_mm", "max"),
            rainy_day_ratio=("rainfall_mm", lambda s: float((s >= 2.5).mean())),
        )
    )

    fallback_profile = (
        daily_df.groupby("village_code", as_index=False)
        .agg(
            avg_rainfall=("rainfall_mm", "mean"),
            median_rainfall=("rainfall_mm", "median"),
            p75_rainfall=("rainfall_mm", q75),
            p90_rainfall=("rainfall_mm", q90),
            max_rainfall=("rainfall_mm", "max"),
            rainy_day_ratio=("rainfall_mm", lambda s: float((s >= 2.5).mean())),
        )
    )

    support_payload = {
        "location_meta": location_meta,
        "calendar_profile": calendar_profile,
        "fallback_profile": fallback_profile,
    }
    return daily_df, village_map, support_payload


def train_model(daily_df: pd.DataFrame) -> LGBMClassifier:
    daily_df["rain_lag_1"] = daily_df.groupby("village_code")["rainfall_mm"].shift(1)
    daily_df["rain_lag_2"] = daily_df.groupby("village_code")["rainfall_mm"].shift(2)
    daily_df["last_avg_rainfall"] = (
        daily_df.groupby("village_code")["rainfall_mm"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
        .fillna(0.0)
    )

    calendar_features = (
        daily_df.groupby(["village_code", "month", "day"], as_index=False)
        .agg(
            avg_rainfall=("rainfall_mm", "mean"),
            rainy_day_ratio=("rainfall_mm", lambda s: float((s >= 2.5).mean())),
        )
    )
    daily_df = daily_df.merge(
        calendar_features,
        on=["village_code", "month", "day"],
        how="left",
    )

    daily_df["risk_label"] = np.select(
        [
            daily_df["rainfall_mm"] < 2.5,
            (daily_df["rainfall_mm"] >= 2.5) & (daily_df["rainfall_mm"] < 10),
            (daily_df["rainfall_mm"] >= 10) & (daily_df["rainfall_mm"] < 30),
        ],
        ["No Risk", "Low", "Medium"],
        default="High",
    )

    train_df = daily_df.dropna(subset=["rain_lag_1", "rain_lag_2"]).copy()
    feature_cols = [
        "month",
        "day",
        "rain_lag_1",
        "rain_lag_2",
        "last_avg_rainfall",
        "avg_rainfall",
        "rainy_day_ratio",
        "village_code",
    ]

    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.06,
        num_leaves=31,
        random_state=42,
    )
    model.fit(train_df[feature_cols], train_df["risk_label"])
    return model


daily_df = load_daily_rainfall()
daily_df, village_map, support_payload = build_support_tables(daily_df)
model = train_model(daily_df)

joblib.dump(model, MODEL_FOLDER / "global_rainfall_model.pkl")
joblib.dump(village_map, MODEL_FOLDER / "village_code_map.pkl")
joblib.dump(support_payload, MODEL_FOLDER / "forecast_support.pkl")

print("Training complete. Saved model, village map, and forecast support files in /models.")
