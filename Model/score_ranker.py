from pathlib import Path
import sys
import json

import pandas as pd
from catboost import CatBoostRanker, Pool

# Ensure project root (parent of this file's directory) is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DataPreparation.fetchPlayerStats import run_snapshots
from DataPreparation.buildfeatues import runFeatureBuilder
from Model.global_norm import add_global_z


def load_model_and_meta(model_path: str = "Model/catboost_ranker.cbm"):
    """Load a trained CatBoostRanker and its metadata."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found: {model_path}. Run train_ranker.py first.")

    meta_path = model_path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}. Run train_ranker.py to regenerate.")

    model = CatBoostRanker()
    model.load_model(str(model_path))

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols = meta["feature_cols"]
    cat_features = meta["cat_features"]
    return model, feature_cols, cat_features


def build_snapshot_features(season: int, snapshot_week: int, snapshots_path: str, features_path: str) -> pd.DataFrame:
    """Use fetchPlayerStats + buildfeatues to build features for a specific snapshot."""
    run_snapshots(
        snapshot_weeks=[snapshot_week],
        out_path=snapshots_path,
        current_year=season,
        lookback_period=0,
    )
    df = runFeatureBuilder(inPath=snapshots_path, outPath=features_path)
    # Add global z-score features using the same scalers as training.
    df = add_global_z(df, scalers_path="Model/global_scalers.json")
    return df


def score_snapshot(season: int, snapshot_week: int, model_path: str = "Model/catboost_ranker.cbm"):
    """Score a specific season/week snapshot using a pre-trained ranker."""
    model, feature_cols, cat_features = load_model_and_meta(model_path=model_path)

    snapshots_path = "Data/TestDataSnapshots.csv"
    features_path = "Data/ModelTestFeatures.csv"

    df = build_snapshot_features(
        season=season,
        snapshot_week=snapshot_week,
        snapshots_path=snapshots_path,
        features_path=features_path,
    )

    print(f"\nScoring snapshot: season={season}, week={snapshot_week}")

    snap_mask = (df["season"] == season) & (df["snapshot_week"] == snapshot_week)
    snap = df.loc[snap_mask].copy()

    if snap.empty:
        raise ValueError("No rows found for the requested snapshot.")

    missing = [c for c in feature_cols if c not in snap.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns in snapshot data: {missing}")

    snap_X = snap[feature_cols]
    snap_pool = Pool(data=snap_X, cat_features=cat_features)
    scores = model.predict(snap_pool)
    snap["score"] = scores

    # Optional: per-player feature contributions (SHAP values).
    # Flip this to 0 to disable if not needed.
    if 1:
        shap_vals = model.get_feature_importance(
            type="ShapValues",
            data=snap_pool,
        )
        # shap_vals shape: (n_players, n_features + 1)
        contrib = shap_vals[:, :-1]
        base = shap_vals[:, -1]
        shap_df = pd.DataFrame(contrib, columns=feature_cols, index=snap.index)
        shap_df["base"] = base
        shap_df["score_from_shap"] = shap_df[feature_cols].sum(axis=1) + shap_df["base"]
        # Attach for downstream inspection by caller (e.g., snap.attrs["shap_df"])
        snap.attrs["shap_df"] = shap_df

    snap = snap.sort_values("score", ascending=False).reset_index(drop=True)
    cols_to_show = [
        c
        for c in [
            "season",
            "snapshot_week",
            "player_display_name",
            "player_id",
            "team",
            "position",
            "rookie",
            "Oroy",
            "score",
        ]
        if c in snap.columns
    ]
    print("\nTop 20 ranked players in snapshot:")
    print(snap[cols_to_show].head(20).to_string(index=False))

    return snap


def wr_feature_importance(
    data_path: str = "Data/ModelFeatures.csv",
    model_path: str = "Model/catboost_ranker.cbm",
):
    """
    Compute feature importance using only wide receivers.

    Uses CatBoost's PredictionValuesChange importance on a WR-only slice of the
    main features table, so you can see which features matter most for WRs.
    """
    model, feature_cols, cat_features = load_model_and_meta(model_path=model_path)

    df = pd.read_csv(data_path, low_memory=False)
    # Ensure global z-features are present, using the same scalers as training.
    df = add_global_z(df, scalers_path="Model/global_scalers.json")

    df_wr = df[df["position"] == "WR"].copy()
    if df_wr.empty:
        raise ValueError("No wide receivers found in the features data.")

    # Rebuild group ids for WRs only, consistent with training logic.
    # IMPORTANT: sort so rows belonging to the same group are contiguous,
    # otherwise CatBoost will complain that queryIds are not grouped.
    if not {"season", "snapshot_week"}.issubset(df_wr.columns):
        raise ValueError("Expected 'season' and 'snapshot_week' columns for grouping.")
    df_wr = df_wr.sort_values(["season", "snapshot_week"]).reset_index(drop=True)
    group_key = df_wr["season"].astype(str) + "_" + df_wr["snapshot_week"].astype(str)
    group_id, _ = pd.factorize(group_key)

    # Restrict to training feature set
    X_wr = df_wr[feature_cols]
    pool_wr = Pool(data=X_wr, cat_features=cat_features, group_id=group_id)

    importances = model.get_feature_importance(data=pool_wr, type="PredictionValuesChange")
    fi = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

    print("\nWR-only feature importance (PredictionValuesChange):")
    print(fi.head(50).to_string())

    return fi


if __name__ == "__main__":
    # Default example: 2020 week 6
    score_snapshot(season=2022, snapshot_week=18)
    wr_feature_importance()