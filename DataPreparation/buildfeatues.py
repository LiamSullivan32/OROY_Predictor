import numpy as np
import pandas as pd
from pathlib import Path


class FeatureBuilder:

    def __init__(self):
        self.df: pd.DataFrame | None = None

    def load_csv(self, path: str = "Data/FilteredPlayerData_Snapshots.csv", usecols=None) -> pd.DataFrame:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"CSV not found: {p}")
        df = pd.read_csv(p, usecols=usecols, low_memory=False)
        self.df = df
        return df

    def _safe_div(self, num: pd.Series, den: pd.Series) -> pd.Series:
        den = den.replace({0: np.nan})
        out = num.astype(float) / den.astype(float)
        return out.fillna(0.0)

    def add_features(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Call load_csv() first")
        df = self.df.copy()

        # Basic availability
        df["games_played"] = df.get("games", 0)

        # Constrain WOPR to WR only; set others to 0 and fill missing as 0 for WR with no targets
        if "wopr" in df.columns:
            if "position" in df.columns:
                df["wopr"] = np.where(df["position"].astype(str) == "WR", df["wopr"].fillna(0.0), 0.0)
            else:
                # If position is unavailable, at least fill NaNs to 0 to avoid missing values
                df["wopr"] = df["wopr"].fillna(0.0)

        # Per-attempt/efficiency
        df["yards_per_att"] = self._safe_div(df.get("passing_yards", 0), df.get("attempts", 0))
        df["td_pct"] = self._safe_div(df.get("passing_tds", 0), df.get("attempts", 0))
        df["int_pct"] = self._safe_div(df.get("passing_interceptions", 0), df.get("attempts", 0))
        df["epa_per_att"] = self._safe_div(df.get("passing_epa", 0), df.get("attempts", 0))
        df["comp_pct"] = self._safe_div(df.get("completions", 0), df.get("attempts", 0))

        df["yards_per_carry"] = self._safe_div(df.get("rushing_yards", 0), df.get("carries", 0))

        touches = df.get("carries", 0).fillna(0) + df.get("receptions", 0).fillna(0)
        df["yards_per_touch"] = self._safe_div(df.get("rushing_yards", 0).fillna(0) + df.get("receiving_yards", 0).fillna(0), touches)

        df["yards_per_target"] = self._safe_div(df.get("receiving_yards", 0), df.get("targets", 0))
        df["catch_rate"] = self._safe_div(df.get("receptions", 0), df.get("targets", 0))
        df["yac_pct"] = self._safe_div(df.get("receiving_yards_after_catch", 0), df.get("receiving_yards", 1))

        # Generic scoring to date
        df["total_tds"] = (
            df.get("passing_tds", 0).fillna(0)
            + df.get("rushing_tds", 0).fillna(0)
            + df.get("receiving_tds", 0).fillna(0)
        )

        self.df = df
        return df

    def drop_redundant(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Call load_csv() first")
        df = self.df.copy()

        # Decide WOPR vs shares: keep WOPR, drop shares if present
        drop_cols = []
        if "wopr" in df.columns:
            drop_cols += [c for c in ["target_share", "air_yards_share"] if c in df.columns]

        # PACR/RACR are functions of raw parts; drop them to reduce redundancy
        drop_cols += [c for c in ["pacr", "racr"] if c in df.columns]

        # Fantasy points are linear combos of yards/TD/receptions
        drop_cols += [c for c in ["fantasy_points", "fantasy_points_ppr"] if c in df.columns]

        # Penalties often low signal (optional drop)
        drop_cols += [c for c in ["penalties", "penalty_yards"] if c in df.columns]

        # Drop per-game count features (redundant with totals + games)
        pg_cols = [
            "pass_yards_pg", "pass_tds_pg", "ints_pg", "att_pg", "comp_pg",
            "rush_yds_pg", "rush_tds_pg", "carries_pg",
            "targets_pg", "rec_pg", "rec_yds_pg", "rec_tds_pg",
            "tds_pg",
        ]
        drop_cols += [c for c in pg_cols if c in df.columns]

        # Drop if present
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        self.df = df
        return df

    def save_csv(self, path: str = "Data/ModelFeatures.csv") -> str:
        if self.df is None:
            raise RuntimeError("No DataFrame to save. Call load_csv() and add_features().")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(p, index=False)
        return str(p)

    def add_snapshot_context(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Call load_csv() first")
        df = self.df.copy()
        # games_played_pct and pct_season if team_games present
        if "team_games" in df.columns:
            df["games_played_pct"] = self._safe_div(df.get("games", 0), df.get("team_games", 0))
            # Scheduled games: 17 from 2021 on, else 16
            scheduled = np.where(df.get("season", 0).values >= 2021, 17, 16)
            df["pct_season"] = self._safe_div(df.get("team_games", 0), pd.Series(scheduled, index=df.index))
        else:
            # Fallbacks if not present
            df["games_played_pct"] = 1.0
            df["pct_season"] = 1.0
        self.df = df
        return df

    def add_relative_features(self, by_position: bool = True, z_clip: float = 3.0, min_group_size: int = 5) -> pd.DataFrame:
        """Add season/snapshot-relative percentiles and z-scores for key stats.

        - Groups by (season, snapshot_week) if snapshot_week exists, else by season.
        - Optionally also groups by position within snapshot.
        - Computes both percentiles (robust) and z-scores (centered), with guards.
        """
        if self.df is None:
            raise RuntimeError("Call load_csv() first")
        df = self.df.copy()

        # Curated list of high-signal stats (include volume + efficiency + context)
        stats = [
            # Passing
            "attempts", "passing_yards", "passing_tds", "passing_interceptions",
            "passing_epa", "passing_cpoe", "yards_per_att", "epa_per_att", "int_pct",
            # Rushing
            "carries", "rushing_yards", "rushing_tds", "yards_per_carry",
            # Receiving
            "targets", "receptions", "receiving_yards", "receiving_tds",
            "yards_per_target", "catch_rate", "wopr",
            # Aggregate/context
            "total_tds"]#, "win_pct",
        #]
        stats = [c for c in stats if c in df.columns]
        if not stats:
            self.df = df
            return df

        # Metrics where lower values are better; flip for percentile/z so higher=better
        lower_is_better = {c: True for c in ["int_pct", "passing_interceptions"] if c in df.columns}

        # Grouping keys
        has_snap = "snapshot_week" in df.columns
        base_keys = ["season"] + (["snapshot_week"] if has_snap else [])
        group_all = df.groupby(base_keys, dropna=False)

        def _add_percentiles(group, cols, prefix):
            for c in cols:
                # We want higher percentile to always mean "better".
                # For higher-is-better metrics => ascending=True so max gets pct=1.0
                # For lower-is-better metrics => ascending=False so min gets pct=1.0
                asc = not lower_is_better.get(c, False)
                df[f"{c}_{prefix}_pct"] = group[c].rank(pct=True, ascending=asc)

        def _add_zscores(group, cols, prefix):
            # compute group-wise stats lazily per column to reduce memory
            # also publish group size (once)
            size = group[cols[0]].transform("size") if cols else None
            for c in cols:
                mean = group[c].transform("mean")
                std = group[c].transform("std")
                z = (df[c] - mean) / std
                # guards for std ~ 0 or very small groups
                z = np.where((std.abs() < 1e-8) | (size < min_group_size), 0.0, z)
                sign = -1.0 if lower_is_better.get(c, False) else 1.0
                df[f"{c}_{prefix}_z"] = np.clip(sign * z, -z_clip, z_clip)
            if size is not None:
                df[f"{prefix}_group_size"] = size

        # Apply for all rookies in snapshot
        #_add_percentiles(group_all, stats, "season")
        #_add_zscores(group_all, stats, "season")

        # Also within-position if requested and position exists
        if by_position and "position" in df.columns:
            group_pos = df.groupby(base_keys + ["position"], dropna=False)
            _add_percentiles(group_pos, stats, "pos")
            _add_zscores(group_pos, stats, "pos")

        self.df = df
        return df
    
def runFeatureBuilder(inPath="Data/FilteredPlayerData_Snapshots.csv", outPath='Data/ModelFeatures.csv'):
    fb = FeatureBuilder()
    fb.load_csv(path=inPath)  # from fetch pipeline
    fb.add_features()
    fb.add_snapshot_context()
    fb.add_relative_features()
    fb.drop_redundant()
    out = fb.save_csv(path=outPath)
    print(f"Wrote features: {out}")
    return fb.df

if __name__ == "__main__":
    fb = FeatureBuilder()
    fb.load_csv()  # from fetch pipeline
    fb.add_features()
    fb.add_snapshot_context()
    fb.add_relative_features()
    fb.drop_redundant()
    out = fb.save_csv()
    print(f"Wrote features: {out}")
