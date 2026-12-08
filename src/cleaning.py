# PART A
import numpy as np
import pandas as pd

MISSING_AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def _count_missing(df: pd.DataFrame) -> int:
    """Return total missing cells across the four audited feature columns."""
    return int(df[MISSING_AUDIT_COLS].isna().sum().sum())


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders keeping the literal string 'NA' intact for step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Run the four ordered cleaning steps on raw orders and return (df, audit_log)."""
    audit_log: list[dict] = []
    df = df.copy()
    audit_log.append({"step": "Raw", "rows": len(df), "missing_cells": _count_missing(df)})

    df = df.drop_duplicates(keep="first").copy()
    audit_log.append(
        {"step": "1. Deduplicate", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    df["city"] = (
        df["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    df["weather"] = df["weather"].astype(str).str.strip().replace("NA", np.nan)
    audit_log.append(
        {"step": "2. Standardise strings", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    ts_str = df["order_ts"].astype(str).str.strip()
    slash_mask = ts_str.str.contains("/", regex=False)
    ts_day_first = pd.to_datetime(ts_str.loc[slash_mask], format="%d/%m/%Y %H:%M")
    ts_year_first = pd.to_datetime(ts_str.loc[~slash_mask], format="%Y-%m-%d %H:%M")
    df["order_ts"] = pd.concat([ts_day_first, ts_year_first]).sort_index()
    audit_log.append(
        {"step": "3. Correct types", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    df = df[
        (df["items"] >= 1) & (df["distance_km"].isna() | (df["distance_km"] > 0))
    ].copy()
    audit_log.append(
        {"step": "4. Remove impossible values", "rows": len(df), "missing_cells": _count_missing(df)}
    )

    return df.reset_index(drop=True), audit_log


def assert_cleaned_orders(df: pd.DataFrame) -> None:
    """Fail loudly if any post-cleaning data invariant is violated."""
    assert df.duplicated().sum() == 0, "Duplicate rows remain after cleaning"
    assert set(df["city"].unique()) == VALID_CITIES, f"Unexpected cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "Rows with items < 1 remain"
    assert (df["distance_km"].dropna() > 0).all(), "Non-positive distance_km values remain"
    assert df["order_ts"].notna().all(), "Unparsed order_ts values found"
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), "order_ts before 2026-01-01"
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), "order_ts after 2026-04-30"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Flag order_value_inr IQR outliers using fences computed on train only."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower) | (train_out["order_value_inr"] > upper)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower) | (test_out["order_value_inr"] > upper)
    ).astype(int)

    info = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "train_outliers": int(train_out["is_value_outlier"].sum()),
        "test_outliers": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, info


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Impute numeric medians and weather mode learned on train only."""
    train_imp = train.copy()
    test_imp = test.copy()

    num_cols = ["distance_km", "prep_time_min", "rider_load"]
    medians = {col: float(train_imp[col].median()) for col in num_cols}
    weather_mode = str(train_imp["weather"].mode()[0])

    for col, med in medians.items():
        train_imp[col] = train_imp[col].fillna(med)
        test_imp[col] = test_imp[col].fillna(med)

    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed"

    impute_values = {**medians, "weather_mode": weather_mode}
    return train_imp, test_imp, impute_values