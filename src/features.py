# PART B
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Constants: targets, post-outcome leaky columns, and ID columns
TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
LEAKY_COLS = ("refund_issued", "delivery_time_min", "cancelled")
ID_COLS = ("order_id", "customer_id", "restaurant_id", "order_ts")

WEATHER_SEVERITY_MAP = {"clear": 0, "rain": 1, "heavy_rain": 2}
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine"]

NUMERIC_FEATURES = [
    # Raw order-time numerical & binary features
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    # Joined restaurant & customer order-time attributes
    "rating",
    "avg_prep_min",
    "price_tier",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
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
    "prep_diff_from_avg",
    "prep_ratio_avg",
    "weather_severity",
    "distance_x_load",
    "distance_x_weather",
    "value_vs_cust_avg",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_reference_tables(
    restaurants_path: str = "data/restaurants.csv",
    customers_path: str = "data/customers.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the restaurant and customer lookup tables."""
    restaurants = pd.read_csv(restaurants_path)
    customers = pd.read_csv(customers_path)
    return restaurants, customers


def join_reference_tables(
    df: pd.DataFrame,
    restaurants: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join restaurant and customer features onto orders without duplicating city."""
    out = df.copy()

    rest_cols = ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
    cust_cols = [
        "customer_id",
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
    ]

    out = out.merge(restaurants[rest_cols], on="restaurant_id", how="left")
    out = out.merge(customers[cust_cols], on="customer_id", how="left")

    joined_cols = ["cuisine", "rating", "avg_prep_min", "price_tier", "monthly_orders"]
    missing = int(out[joined_cols].isna().sum().sum())
    assert missing == 0, f"Unmatched reference rows found: {missing}"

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
    """Construct order-time domain ratios, log transforms, and congestion interactions."""
    out = df.copy()
    out["log_order_value"] = np.log1p(out["order_value_inr"].clip(lower=0.0))
    out["value_per_item"] = out["order_value_inr"] / out["items"].clip(lower=1)
    out["prep_diff_from_avg"] = out["prep_time_min"] - out["avg_prep_min"]
    out["prep_ratio_avg"] = out["prep_time_min"] / out["avg_prep_min"].clip(lower=1.0)

    weather_sev = out["weather"].map(WEATHER_SEVERITY_MAP)
    assert weather_sev.notna().all(), f"Unexpected weather values: {out['weather'].unique()}"
    out["weather_severity"] = weather_sev.astype(int)

    out["distance_x_load"] = out["distance_km"] * out["rider_load"]
    out["distance_x_weather"] = out["distance_km"] * out["weather_severity"]
    out["value_vs_cust_avg"] = (
        out["order_value_inr"] / out["avg_order_value_inr"].clip(lower=1.0)
    )
    return out

def build_feature_matrix(
    df: pd.DataFrame,
    restaurants: pd.DataFrame | None = None,
    customers: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the canonical order-time feature matrix with all IDs and leaky columns excluded."""
    if restaurants is None or customers is None:
        restaurants, customers = load_reference_tables()

    out = join_reference_tables(df, restaurants, customers)
    out = add_temporal_features(out)
    out = add_domain_features(out)

    forbidden = set(LEAKY_COLS) | set(ID_COLS)
    out = out.drop(columns=[c for c in forbidden if c in out.columns])

    features = out[FEATURE_COLUMNS].copy()
    assert not (set(features.columns) & forbidden), "Leaky or ID column found in features!"
    assert int(features.isna().sum().sum()) == 0, "Missing values remain in feature matrix!"
    return features


def prepare_eta_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    restaurants: pd.DataFrame | None = None,
    customers: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Build leak-free (X_train, y_train, X_test, y_test) for Part B Stage 1 ETA regression."""
    if restaurants is None or customers is None:
        restaurants, customers = load_reference_tables()

    X_train = build_feature_matrix(train_df, restaurants, customers).reset_index(drop=True)
    X_test = build_feature_matrix(test_df, restaurants, customers).reset_index(drop=True)
    y_train = train_df[TARGET_ETA].astype(float).reset_index(drop=True)
    y_test = test_df[TARGET_ETA].astype(float).reset_index(drop=True)

    assert list(X_train.columns) == list(X_test.columns), "Train/test feature mismatch!"
    return X_train, y_train, X_test, y_test


def build_eta_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for Stage 1 (must be fit on train only)."""
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )