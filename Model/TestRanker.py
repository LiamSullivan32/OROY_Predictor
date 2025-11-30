from pathlib import Path
import sys

import pandas as pd


# Keep TestRanker as a thin wrapper that uses the train/score modules.
from train_ranker import train_ranker
from score_ranker import score_snapshot, wr_feature_importance


def main():
    # Example usage: train once, then score a single snapshot.
    train_ranker(data_path="Data/ModelFeatures.csv", model_path="Model/catboost_ranker.cbm")
    score_snapshot(season=2021, snapshot_week=17, model_path="Model/catboost_ranker.cbm")
    wr_feature_importance(data_path="Data/ModelFeatures.csv", model_path="Model/catboost_ranker.cbm")


if __name__ == "__main__":
    main()
