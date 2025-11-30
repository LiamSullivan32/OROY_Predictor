from pathlib import Path
import sys

# Ensure project root (parent of this file's directory) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from DataPreparation.fetchPlayerStats import run_snapshots
from DataPreparation.buildfeatues import runFeatureBuilder
from train_ranker import train_ranker
from score_ranker import score_snapshot, wr_feature_importance


def run_full_pipeline(
    train_snapshot_weeks=None,
    train_current_year: int = 2020,
    train_lookback: int = 10,
    score_season: int = 2025,
    score_week: int = 13,
):
    """
    Debug helper to run the full pipeline end-to-end:

    1) Fetch weekly rookie stats and build snapshots.
    2) Build model features from snapshots.
    3) Train CatBoost ranker on ModelFeatures.csv.
    4) Score a specific season/week snapshot.
    5) Print WR-only feature importance.
    """
    if train_snapshot_weeks is None:
        train_snapshot_weeks = [4, 8, 12, 14, 17]
        train_snapshot_weeks = [i for i in range(17)]

    print("=== Step 1: Fetch weekly stats and build snapshots ===")
    snapshots_path = "Data/FilteredPlayerData_Snapshots.csv"
    run_snapshots(
        snapshot_weeks=train_snapshot_weeks,
        out_path=snapshots_path,
        current_year=train_current_year,
        lookback_period=train_lookback,
    )

    print("=== Step 2: Build model features from snapshots ===")
    features_path = "Data/ModelFeatures.csv"
    df_features = runFeatureBuilder(inPath=snapshots_path, outPath=features_path)
    print(f"Features shape: {df_features.shape}")

    print("=== Step 3: Train ranker on ModelFeatures.csv ===")
    model, feature_cols, cat_features = train_ranker(
        data_path=features_path,
        model_path="Model/catboost_ranker.cbm",
    )

    print("=== Step 4: Score a specific snapshot ===")
    snap = score_snapshot(
        season=score_season,
        snapshot_week=score_week,
        model_path="Model/catboost_ranker.cbm",
    )

    # If SHAP was enabled in score_ranker, shap_df will be attached.
    shap_df = snap.attrs.get("shap_df")
    if shap_df is not None:
        print("\nAttached SHAP contributions available via snap.attrs['shap_df']")

    print("=== Step 5: WR-only feature importance ===")
    wr_feature_importance(
        data_path=features_path,
        model_path="Model/catboost_ranker.cbm",
    )

    return df_features, snap


if __name__ == "__main__":
    run_full_pipeline()

