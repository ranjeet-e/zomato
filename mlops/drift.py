"""Part E Task 5: KS test and PSI drift detection for unshifted and shifted test data."""

import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_MONITOR_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]


def _psi_from_shares(expected: np.ndarray, actual: np.ndarray) -> float:
    exp = np.where(expected == 0.0, 1e-4, expected)
    act = np.where(actual == 0.0, 1e-4, actual)
    return float(np.sum((act - exp) * np.log(act / exp)))


def _drift_flag(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_psi(ref: np.ndarray, cur: np.ndarray) -> tuple[float, int]:
    """10-quantile PSI dropping duplicate edges; 1e-4 added to empty bins."""
    raw_edges = np.quantile(ref, np.linspace(0.0, 1.0, 11))
    edges = np.unique(raw_edges)
    if len(edges) <= 2:
        # Collapses to a single bin (e.g. promo_used) -> PSI = 0 by definition
        return 0.0, 1

    edges[0] = -np.inf
    edges[-1] = np.inf
    n_bins = len(edges) - 1
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    exp = ref_counts / len(ref)
    act = cur_counts / len(cur)
    return _psi_from_shares(exp, act), n_bins


def compute_weather_psi(ref_s: pd.Series, cur_s: pd.Series) -> tuple[float, int]:
    cats = ["clear", "rain", "heavy_rain", "missing"]
    r = ref_s.fillna("missing")
    c = cur_s.fillna("missing")
    exp = np.array([(r == cat).mean() for cat in cats], dtype=float)
    act = np.array([(c == cat).mean() for cat in cats], dtype=float)
    return _psi_from_shares(exp, act), len(cats)


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_MONITOR_COLS:
        r_vals = ref_df[col].dropna().to_numpy(dtype=float)
        c_vals = cur_df[col].dropna().to_numpy(dtype=float)
        ks_res = stats.ks_2samp(r_vals, c_vals)
        psi, n_bins = compute_numeric_psi(r_vals, c_vals)
        rows.append({
            "feature": col,
            "bins": n_bins,
            "ks_stat": round(float(ks_res.statistic), 4),
            "ks_p": round(float(ks_res.pvalue), 4),
            "psi": round(psi, 4),
            "status": _drift_flag(psi),
        })

    w_psi, w_bins = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append({
        "feature": "weather (4-cat incl. missing)",
        "bins": w_bins,
        "ks_stat": "-",
        "ks_p": "-",
        "psi": round(w_psi, 4),
        "status": _drift_flag(w_psi),
    })
    return pd.DataFrame(rows)


def make_shifted_test(test_df: pd.DataFrame) -> pd.DataFrame:
    """Increase distance_km by +4 and relabel non-heavy_rain weather (seed 42) to reach 25% heavy_rain."""
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    target_heavy = round(0.25 * len(shifted))
    is_heavy = shifted["weather"] == "heavy_rain"
    n_current = int(is_heavy.sum())
    n_to_flip = target_heavy - n_current

    rng = np.random.default_rng(42)
    non_heavy_idx = shifted.index[~is_heavy].to_numpy()
    chosen_idx = rng.choice(non_heavy_idx, size=n_to_flip, replace=False)
    shifted.loc[chosen_idx, "weather"] = "heavy_rain"
    print(f"Shifted test weather: {n_current}/{len(shifted)} -> flipped {n_to_flip} rows -> {int((shifted['weather'] == 'heavy_rain').sum())}/{len(shifted)} heavy_rain")
    return shifted


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    print(f"Missing weather counts -> train: {int(train_df['weather'].isna().sum())}/{len(train_df)} | test: {int(test_df['weather'].isna().sum())}/{len(test_df)}")

    print("\n=== Drift Table (a): train.csv vs unshifted test.csv ===")
    print(evaluate_drift(train_df, test_df).to_string(index=False))

    shifted_df = make_shifted_test(test_df)
    print("\n=== Drift Table (b): train.csv vs shifted test.csv ===")
    print(evaluate_drift(train_df, shifted_df).to_string(index=False))


if __name__ == "__main__":
    main()
