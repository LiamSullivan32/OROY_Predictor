from pathlib import Path
import sys

import pandas as pd
from catboost import CatBoostRanker, Pool

# Ensure project root (parent of this file's directory) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Model.global_norm import add_global_z


def load_training_data(data_path: str = "Data/ModelFeatures.csv"):
    """Load and prepare training data from the main features CSV."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Features CSV not found: {path}")
    df = pd.read_csv(path, low_memory=False)

    # Basic columns we need
    for col in ["season", "snapshot_week", "Oroy"]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in {data_path}")

    # Drop rows with missing group or label
    df = df.dropna(subset=["season", "snapshot_week", "Oroy"]).reset_index(drop=True)

    # Ensure label is numeric 0/1
    df["Oroy"] = df["Oroy"].astype(int)

    # IMPORTANT: sort so each (season, snapshot_week) block is contiguous
    df = df.sort_values(["season", "snapshot_week"]).reset_index(drop=True)

    # Build ranking groups: season + snapshot_week
    group_key = df["season"].astype(str) + "_" + df["snapshot_week"].astype(str)
    group_id, _ = pd.factorize(group_key)
    df["group_id"] = group_id

    # Feature selection: drop IDs, label, grouping, and obvious non-features
    ignore = {
        "season",
        "snapshot_week",
        "Oroy",
        "group_id",
        "player_id",
        "player_display_name",
        "team",
    }
    feature_cols = [c for c in df.columns if c not in ignore]
    X = df[feature_cols]

    # Categorical features (object dtype)
    cat_features = [c for c in feature_cols if X[c].dtype == "object"]

    return df, feature_cols, cat_features


def train_ranker(data_path: str = "Data/ModelFeatures.csv", model_path: str = "Model/catboost_ranker.cbm"):
    """Train CatBoostRanker once and save to disk."""
    from catboost import CatBoostRanker, Pool

    df, feature_cols, cat_features = load_training_data(data_path=data_path)
    # Add global z-score features (computed from training data on first call,
    # then reused from JSON for consistency with future scoring).
    df = add_global_z(df, scalers_path="Model/global_scalers.json")
    extra_cols = [c for c in df.columns if c.endswith("_global_z")]
    feature_cols = feature_cols + extra_cols

    X = df[feature_cols]
    label = df["Oroy"]
    group_id = df["group_id"]

    train_pool = Pool(
        data=X,
        label=label,
        group_id=group_id,
        cat_features=cat_features,
    )

    model = CatBoostRanker(
        loss_function="YetiRank",
        iterations=500,
        learning_rate=0.025,
        depth=8,
        random_seed=42,
    )

    print("Training ranker on OROY label...")
    model.fit(train_pool, verbose=100)

    importances = model.get_feature_importance(train_pool)  # or model.get_feature_importance()
    fi = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

    print("\nTop 30 features by importance:")
    print(fi.head(30).to_string())

    # Save model and metadata needed for scoring
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    meta = {
        "feature_cols": feature_cols,
        "cat_features": cat_features,
    }
    import json

    meta_path = model_path.with_suffix(".meta.json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved model to {model_path}")
    print(f"Saved metadata to {meta_path}")

    return model, feature_cols, cat_features


if __name__ == "__main__":
    train_ranker()
