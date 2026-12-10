# PART B
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# 1. Constants: targets, post-outcome leaky columns, and ID columns
TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
LEAKY_COLS = ("refund_issued", "delivery_time_min", "cancelled", "is_value_outlier")
ID_COLS = ("order_id", "customer_id", "restaurant_id", "order_ts")

CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "items_bin"]

NUMERIC_FEATURES = [
    # Raw order-time numerical & binary features
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "restaurant_freq",
    "distance_x_rain",
    # Joined restaurant attributes
    "rating",
    "avg_prep_min",
    "price_tier",
    # Temporal features from order_ts
    "order_hour",
    "order_dayofweek",
    "is_weekend",
    "is_lunch_rush",
    "is_peak_hour",
    "is_late_night",
    "hour_sin",
    "hour_cos",
    # Domain & interaction features
    "log_order_value",
    "value_per_item",
    "prep_ratio_avg",
    "distance_x_load",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@lru_cache(maxsize=1)
def load_restaurants(restaurants_path: str = "data/restaurants.csv") -> pd.DataFrame:
    """Load the restaurant lookup table once per process."""
    return pd.read_csv(restaurants_path)


def join_reference_tables(df: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    """Left-join restaurant attributes onto orders if not already present."""
    out = df.copy()
    rest_cols = ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
    if "cuisine" not in out.columns:
        out = out.merge(restaurants[rest_cols], on="restaurant_id", how="left")

    joined_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    missing = int(out[joined_cols].isna().sum().sum())
    assert missing == 0, f"Unmatched restaurant rows found: {missing}"
    return out


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar, rush-window, and cyclical hour features from order_ts."""
    out = df.copy()
    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour.astype(int)
    dayofweek = ts.dt.day_of_week.astype(int)

    out["order_hour"] = hour
    out["order_dayofweek"] = dayofweek
    out["is_weekend"] = (dayofweek >= 5).astype(int)
    out["is_lunch_rush"] = ((hour >= 12) & (hour <= 14)).astype(int)
    out["is_peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(int)
    out["is_late_night"] = (hour >= 22).astype(int)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    return out


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct order-time domain ratios, log transforms, interactions, and bins."""
    out = df.copy()
    out["log_order_value"] = np.log1p(out["order_value_inr"].clip(lower=0.0))
    out["value_per_item"] = out["order_value_inr"] / out["items"].clip(lower=1)
    out["prep_ratio_avg"] = out["prep_time_min"] / out["avg_prep_min"].clip(lower=1.0)
    out["distance_x_load"] = out["distance_km"] * out["rider_load"]

    is_rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["distance_x_rain"] = out["distance_km"] * is_rain
    out["items_bin"] = pd.cut(
        out["items"], bins=[0, 2, 4, 100], labels=["small", "medium", "large"]
    ).astype(str)
    return out


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Build the canonical order-time feature matrix with all IDs and leaky columns excluded."""
    restaurants = load_restaurants()
    out = join_reference_tables(df, restaurants)
    out = add_temporal_features(out)
    out = add_domain_features(out)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0.0).astype(float)

    forbidden = set(LEAKY_COLS) | set(ID_COLS)
    out = out.drop(columns=[c for c in forbidden if c in out.columns])

    features = out[FEATURE_COLUMNS].copy()
    assert not (set(features.columns) & forbidden), "Leaky or ID column found in features!"
    return features


def make_feature_transformer(freq_counts: dict) -> FunctionTransformer:
    """Wrap build_features so training-set restaurant frequencies travel inside saved pipelines."""
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)


def build_eta_preprocessor(scale_numeric: bool = True, drop_first: bool = True) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for Stage 1 & 2 (must be fit on train only)."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_eta_val_split(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single canonical 80/20 ETA validation split (seed 42)."""
    return train_test_split(train_df, test_size=0.2, random_state=42)