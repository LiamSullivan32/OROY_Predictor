from pathlib import Path
import json

import pandas as pd


# Base numeric features to derive global z-scores for.
GLOBAL_Z_FEATURES = [
    "attempts",
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "passing_epa",
    "passing_cpoe",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "targets",
    "receptions",
    "receiving_yards",
    "receiving_tds",
    "wopr",
    "total_tds",
    #"win_pct",
]


def _ensure_global_scalers(
    df: pd.DataFrame,
    scalers_path: str = "Model/global_scalers.json",
) -> dict:
    """
    Ensure global mean/std scalers exist on disk.

    If the JSON file exists, load it. Otherwise, compute mean/std for each
    feature in GLOBAL_Z_FEATURES from the provided DataFrame, save to JSON,
    and return the scalers dict.
    """
    scalers_file = Path(scalers_path)
    if scalers_file.exists():
        with scalers_file.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        # Drop any scalers that are no longer in GLOBAL_Z_FEATURES
        scalers = {k: v for k, v in existing.items() if k in GLOBAL_Z_FEATURES}
        # If we removed any keys (e.g., legacy 'win_pct'), persist the cleaned file
        if set(scalers.keys()) != set(existing.keys()):
            scalers_file.parent.mkdir(parents=True, exist_ok=True)
            with scalers_file.open("w", encoding="utf-8") as f:
                json.dump(scalers, f, indent=2)
        return scalers

    scalers: dict[str, dict[str, float]] = {}
    for col in GLOBAL_Z_FEATURES:
        if col not in df.columns:
            continue
        mean = float(df[col].mean())
        std = float(df[col].std())
        if std == 0 or pd.isna(std):
            std = 1e-8
        scalers[col] = {"mean": mean, "std": std}

    scalers_file.parent.mkdir(parents=True, exist_ok=True)
    with scalers_file.open("w", encoding="utf-8") as f:
        json.dump(scalers, f, indent=2)

    return scalers


def add_global_z(
    df: pd.DataFrame,
    scalers_path: str = "Model/global_scalers.json",
) -> pd.DataFrame:
    """
    Add *_global_z columns to df using global mean/std scalers.

    - On first call (when scalers JSON does not exist), scalers are computed
      from the passed DataFrame and saved.
    - On subsequent calls (e.g., for test seasons), the saved scalers are reused.
    """
    scalers = _ensure_global_scalers(df, scalers_path=scalers_path)

    df = df.copy()
    for col, stats in scalers.items():
        if col not in df.columns:
            continue
        mean = stats["mean"]
        std = stats["std"]
        z = (df[col].astype(float) - mean) / std
        df[f"{col}_global_z"] = z
    return df
