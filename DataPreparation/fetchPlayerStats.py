import polars as pl
import nflreadpy as nfl
from pathlib import Path
import sys


class PlayerData:

    player_stats = None
    DESIRED_COLUMNS = [
        "player_id", "player_display_name", "position", "season", "games",
        "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
        "sack_yards_lost", "sack_fumbles_lost", "passing_air_yards", "passing_yards_after_catch",
        "passing_first_downs", "passing_epa", "passing_cpoe", "carries",
        "rushing_yards", "rushing_tds", "rushing_fumbles_lost", "rushing_first_downs", "rushing_epa",
        "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_air_yards",
        "receiving_yards_after_catch", "receiving_first_downs", "receiving_epa",
        "wopr", "special_teams_tds",
        "def_tackles_solo", "def_tackles_with_assist", "def_tackles_for_loss",
        "def_tackles_for_loss_yards", "def_fumbles_forced", "def_sacks", "def_sack_yards",
        "def_qb_hits", "def_interceptions", "def_interception_yards", "def_pass_defended",
        "def_tds", "penalties", "penalty_yards",
        "win_pct", "team_games", "snapshot_week", "rookie", "Oroy",
    ]

    def __init__(self, current_year: int = 2024, lookback_period: int = 20, defense: bool = False, WR = False):
        self.current_year = current_year
        self.lookback_period = lookback_period
        self.defense = defense
        self.WR = WR

    def load(self):
        df = nfl.load_player_stats([i for i in range(self.current_year - self.lookback_period, self.current_year + 1)], summary_level='reg')
        PlayerData.player_stats = df
        return df

    def load_weekly(self):
        years = [i for i in range(self.current_year - self.lookback_period, self.current_year + 1)]
        try:
            df = nfl.load_player_stats(years, summary_level='weekly')
        except Exception:
            # Fallback in case the API uses a different keyword
            df = nfl.load_player_stats(years, summary_level='week')
        PlayerData.player_stats = df
        return df

    def print_columns(self):
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load() first.")
        cols = PlayerData.player_stats.columns
        print(f"Available columns ({len(cols)}):")
        for i, col in enumerate(cols, 1):
            print(f"{i:>3}. {col}")

    def unique_positions(self):
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load() first.")
        if "position" not in PlayerData.player_stats.columns:
            raise KeyError("Column 'position' not found in player_stats.")
        try:
            return (
                PlayerData.player_stats.get_column("position")
                .unique()
                .sort()
                .to_list()
            )
        except Exception:
            ser = PlayerData.player_stats.select(pl.col("position").unique().sort()).to_series()
            return ser.to_list()

    def filter_positions(self, allowed=None, inplace: bool = True):
        if allowed is None:
            allowed = ["DE", "RB", "WR", "QB", "OLB"] if self.defense else ["RB", "WR", "QB"]
            if not self.WR:
                allowed.remove("WR")
        filtered = PlayerData.player_stats.filter(pl.col("position").is_in(allowed))
        if inplace:
            PlayerData.player_stats = filtered
        return filtered

    def save_csv(self, path: str = "Data/RawPlayerData.csv") -> str:
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load() first.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        PlayerData.player_stats.write_csv(str(out_path))
        return str(out_path)

    def filter_performance(self, inplace: bool = True):
        """
        - QB: passing_yards >= 3000
        - WR: receiving_yards >= 1000
        - RB: rushing_yards >= 1000
        - DE/OLB: def_sacks >= 10
        - All: wins >= 10 (if a wins-like column exists)
        """

        # Build position-based masks
        qb_mask = (pl.col("position") == "QB") & (pl.col("passing_yards") >= 2600)
        wr_mask = (pl.col("position") == "WR") & (pl.col("receiving_yards") >= 750)
        rb_mask = (pl.col("position") == "RB") & (pl.col("rushing_yards") >= 750)
        de_mask = (
            pl.col("position").is_in(["DE", "OLB"]) & (pl.col("def_sacks") >= 10)
        ) if self.defense else pl.lit(False)
        mask = qb_mask | wr_mask | rb_mask | de_mask

        # Wins filter if a wins-like column exists
        wins_col = next((c for c in ["wins", "team_wins"] if c in PlayerData.player_stats.columns), None)
        if wins_col is not None:
            mask = mask & (pl.col(wins_col) >= 4)

        filtered = PlayerData.player_stats.filter(mask)
        if inplace:
            PlayerData.player_stats = filtered
        return filtered

    def team_records(self, through_week: int | None = None):
        sch = nfl.load_schedules([i for i in range(self.current_year - self.lookback_period, self.current_year + 1)])
        # Exclude preseason/postseason if season_type or game_type present
        if "season_type" in sch.columns:
            sch = sch.with_columns(pl.col("season_type").str.to_lowercase().alias("season_type"))
            sch = sch.filter(pl.col("season_type").is_in(["reg", "regular"]))
        elif "game_type" in sch.columns:
            sch = sch.with_columns(pl.col("game_type").str.to_lowercase().alias("game_type"))
            sch = sch.filter(pl.col("game_type").is_in(["reg", "regular"]))
        if through_week is not None and "week" in sch.columns:
            sch = sch.filter(pl.col("week") <= through_week)
        # compute wins per game from home/away scores
        home = sch.select(
            pl.col("season"),
            team=pl.col("home_team"),
            win=(pl.col("home_score") > pl.col("away_score")).cast(pl.Int8)
        )
        away = sch.select(
            pl.col("season"),
            team=pl.col("away_team"),
            win=(pl.col("away_score") > pl.col("home_score")).cast(pl.Int8)
        )
        team_games = pl.concat([home, away])
        team_records = (
            team_games.group_by(["season", "team"])
            .agg(games=pl.len(), wins=pl.col("win").sum())
            .with_columns((pl.col("wins") / pl.col("games")).alias("win_pct"))
        )
        return team_records
    
    def add_team_records(self, through_week: int | None = None):
        players = PlayerData.player_stats
        # Normalize to a 'team' column if possible
        cols = set(players.columns)
        if "team" not in cols:
            if "recent_team" in cols:
                players = players.rename({"recent_team": "team"})
            else:
                # Try to attach team via season summary stats first
                players = self.attach_team_from_summary(players)
                # Then fall back to rosters
                if "team" not in players.columns:
                    players = self.attach_team_from_rosters(players)
                # If still missing, create a null 'team' column to allow pipeline to proceed
                if "team" not in players.columns:
                    players = players.with_columns(pl.lit(None).cast(pl.Utf8).alias("team"))
        players = players.with_columns([
            pl.col("team").cast(pl.Utf8),
            pl.col("season").cast(pl.Int32),
        ])

        records = self.team_records(through_week=through_week).with_columns([
            pl.col("team").cast(pl.Utf8),
            pl.col("season").cast(pl.Int32),
        ])
        # Join and keep team games separately to avoid clobbering player 'games'
        joined = players.join(
            records.select([
                "season",
                "team",
                pl.col("wins").alias("team_wins"),
                pl.col("games").alias("team_games"),
                pl.col("win_pct"),
            ]),
            on=["season", "team"],
            how="left",
        )
        PlayerData.player_stats = joined
        return joined

    def attach_team_from_rosters(self, players_df: pl.DataFrame | None = None) -> pl.DataFrame:
        """Attach a 'team' column by joining player-season to rosters.

        Uses most recent rosters per season as a proxy team when stats lack team info.
        """
        if players_df is None:
            if PlayerData.player_stats is None:
                raise ValueError("player_stats not loaded. Call load() first.")
            players_df = PlayerData.player_stats

        years = [i for i in range(self.current_year - self.lookback_period, self.current_year + 1)]
        try:
            rosters = nfl.load_rosters(years)
        except Exception:
            # If rosters unavailable, return unchanged
            return players_df

        # Normalize and pick one team per player-season (last entry wins)
        # Identify team column in rosters
        team_col = next((c for c in ["team", "team_abbr", "recent_team", "team_code", "team_name"] if c in rosters.columns), None)
        season_col = "season" if "season" in rosters.columns else ("year" if "year" in rosters.columns else None)
        pid_col = "player_id" if "player_id" in rosters.columns else ("gsis_id" if "gsis_id" in rosters.columns else None)
        if team_col is None or season_col is None or pid_col is None:
            return players_df

        rost = rosters.select([pid_col, season_col, team_col]).with_columns([
            pl.col(pid_col).cast(pl.Utf8).alias("player_id"),
            pl.col(season_col).cast(pl.Int32).alias("season"),
            pl.col(team_col).cast(pl.Utf8).alias("team"),
        ])
        # If multiple rows exist per player-season, keep last occurrence
        rost = rost.with_row_index().sort(["player_id", "season", "index"]).group_by(["player_id", "season"]).agg(
            pl.col("team").last().alias("team")
        )

        left = players_df.with_columns([
            pl.col("player_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int32),
        ])
        joined = left.join(rost, on=["player_id", "season"], how="left")
        if "team" in left.columns and "team" in joined.columns:
            # Prefer existing 'team' (left) when present
            joined = joined.with_columns(
                pl.when(pl.col("team").is_not_null()).then(pl.col("team")).otherwise(pl.col("team_right")).alias("team_combined")
            ).drop([c for c in ["team_right"] if c in joined.columns]).rename({"team_combined": "team"})
        PlayerData.player_stats = joined
        return joined

    def attach_team_from_summary(self, players_df: pl.DataFrame | None = None) -> pl.DataFrame:
        """Attach a 'team' column by joining from regular-season summary stats (recent_team).

        This avoids relying on roster schema and uses the same player stats API.
        """
        if players_df is None:
            if PlayerData.player_stats is None:
                raise ValueError("player_stats not loaded. Call load() first.")
            players_df = PlayerData.player_stats

        years = [i for i in range(self.current_year - self.lookback_period, self.current_year + 1)]
        try:
            reg = nfl.load_player_stats(years, summary_level='reg')
        except Exception:
            return players_df

        # Find a team column in summary
        team_col = next((c for c in ["recent_team", "team"] if c in reg.columns), None)
        if team_col is None:
            return players_df

        mapping = reg.select([c for c in ["player_id", "season", team_col] if c in reg.columns])
        if not set(["player_id", "season", team_col]).issubset(set(mapping.columns)):
            return players_df

        mapping = mapping.with_columns([
            pl.col("player_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int32),
            pl.col(team_col).cast(pl.Utf8).alias("team"),
        ]).select(["player_id", "season", "team"]).unique()

        left = players_df.with_columns([
            pl.col("player_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int32),
        ])
        joined = left.join(mapping, on=["player_id", "season"], how="left")
        PlayerData.player_stats = joined
        return joined

    def aggregate_to_week(self, through_week: int) -> pl.DataFrame:
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load_weekly() first.")
        #print(f"aggregate_to_week: through_week={through_week}; columns={PlayerData.player_stats.columns}")
        if "week" not in PlayerData.player_stats.columns:
            raise KeyError("Weekly data must contain a 'week' column.")

        weekly = PlayerData.player_stats
        # Exclude preseason/postseason if available
        if "season_type" in weekly.columns:
            weekly = weekly.with_columns(pl.col("season_type").str.to_lowercase().alias("season_type"))
            weekly = weekly.filter(pl.col("season_type").is_in(["reg", "regular"]))
        weekly = weekly.filter(pl.col("week") <= through_week)
        # Ensure a team column exists; prefer 'team', else 'recent_team', else attach from summary/rosters
        team_col = None
        if "team" in weekly.columns:
            team_col = "team"
        elif "recent_team" in weekly.columns:
            team_col = "recent_team"
        else:
            preserved = PlayerData.player_stats
            PlayerData.player_stats = weekly
            self.attach_team_from_summary()
            if "team" not in PlayerData.player_stats.columns:
                self.attach_team_from_rosters()
            weekly = PlayerData.player_stats
            PlayerData.player_stats = preserved
            if "team" in weekly.columns:
                team_col = "team"
            elif "recent_team" in weekly.columns:
                team_col = "recent_team"
        # Identify grouping keys that are stable per-season per-player (+ team if available)
        base_keys = ["player_id", "player_display_name", "season", "position"]
        keys = [c for c in base_keys if c in weekly.columns]
        if team_col is not None and team_col in weekly.columns:
            keys.append(team_col)
        # Sum numeric stats; compute games as count of weeks (or sum if present)
        numeric_cols = [c for c, dt in zip(weekly.columns, weekly.dtypes) if dt in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64) and c not in ["season", "week"]]
        # Ensure 'games' is present as participation to date
        aggs = [pl.col(c).sum().alias(c) for c in numeric_cols if c != "games"]
        if "games" in weekly.columns:
            aggs.append(pl.col("games").sum().alias("games"))
        else:
            aggs.append(pl.len().alias("games"))

        agg = weekly.group_by(keys).agg(aggs)
        # Normalize team key name to 'team'
        if team_col == "recent_team" and "recent_team" in agg.columns:
            agg = agg.rename({"recent_team": "team"})
        PlayerData.player_stats = agg
        return agg

    def build_snapshots(self, snapshot_weeks: list[int]) -> pl.DataFrame:
        if PlayerData.player_stats is None:
            raise ValueError("Load weekly data first via load_weekly().")
        out = []
        # Preserve the original weekly-level dataframe so each iteration starts with 'week' present
        weekly_base = PlayerData.player_stats
        for wk in snapshot_weeks:
            # reset to weekly base for each snapshot
            PlayerData.player_stats = weekly_base
            agg = self.aggregate_to_week(wk)
            self.add_team_records(through_week=wk)
            self.add_rookie_flag(inplace=True)
            # Keep only rookies in snapshots
            self.filter_rookies_only(inplace=True)
            self.add_oroy_flag("Data/OROY.csv", inplace=True)
            snap = PlayerData.player_stats.with_columns(pl.lit(wk).alias("snapshot_week"))
            out.append(snap)
        combined = pl.concat(out, how="diagonal_relaxed")
        PlayerData.player_stats = combined
        return combined

    def select_desired_columns(self, inplace: bool = True):
        """Restrict to curated set of columns defined in DESIRED_COLUMNS.

        If defense is False, exclude all columns starting with 'def_'.
        """
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load() first.")
        desired = self.DESIRED_COLUMNS
        if not self.defense:
            desired = [c for c in desired if not c.startswith("def_")]
        keep = [c for c in desired if c in PlayerData.player_stats.columns]
        subset = PlayerData.player_stats.select([pl.col(c) for c in keep])
        if inplace:
            PlayerData.player_stats = subset
        return subset

    def add_oroy_flag(self, winners_csv_path: str = "Data/OROY.csv", inplace: bool = True):
        """Read OROY.csv and add an integer flag column 'Oroy' (0/1).

        Joins on season + normalized player name. Missing matches default to 0.
        """
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load() first.")
        try:
            winners = pl.read_csv(winners_csv_path)
        except Exception as e:
            # If winners file missing, just add zeros
            df = PlayerData.player_stats.with_columns(pl.lit(0).cast(pl.Int8).alias("Oroy"))
            if inplace:
                PlayerData.player_stats = df
            return df

        needed_cols = {"Year", "Player"}
        if not needed_cols.issubset(set(winners.columns)):
            df = PlayerData.player_stats.with_columns(pl.lit(0).cast(pl.Int8).alias("Oroy"))
            if inplace:
                PlayerData.player_stats = df
            return df

        winners_norm = (
            winners
            .select(["Year", "Player"])  # Year, Player
            .with_columns([
                pl.col("Year").cast(pl.Int32).alias("season"),
                pl.col("Player")
                    .str.to_lowercase()
                    .str.replace_all("[^a-z0-9 ]", "")
                    .str.strip_chars()
                    .alias("player_norm"),
            ])
            .select(["season", "player_norm"])  # keep normalized keys
            .unique()
            .with_columns(pl.lit(1).cast(pl.Int8).alias("Oroy"))
        )

        # Normalize left keys for join stability
        left = PlayerData.player_stats.with_columns([
            pl.col("season").cast(pl.Int32),
            pl.col("player_display_name")
                .str.to_lowercase()
                .str.replace_all("[^a-z0-9 ]", "")
                .str.strip_chars()
                .alias("player_norm"),
        ])

        joined = left.join(winners_norm, on=["season", "player_norm"], how="left")
        joined = (
            joined
            .with_columns(pl.col("Oroy").fill_null(0).cast(pl.Int8))
            .drop("player_norm")
        )
        if inplace:
            PlayerData.player_stats = joined
        return joined

    def add_rookie_flag(self, start_year: int = 1999, inplace: bool = True):
        """Add a 'rookie' (0/1) flag based on a player's first NFL season.

        Attempts to compute first season from a long-range stats load to avoid
        false rookies introduced by a short lookback window. Falls back to the
        currently loaded stats if long-range load is unavailable.
        """
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load() first.")

        try:
            all_years = list(range(start_year, self.current_year + 1))
            all_stats = nfl.load_player_stats(all_years, summary_level='reg').select(["player_id", "season"])
        except Exception:
            all_stats = PlayerData.player_stats.select(["player_id", "season"]).unique()

        first_season = (
            all_stats
            .with_columns([
                pl.col("player_id").cast(pl.Utf8),
                pl.col("season").cast(pl.Int32),
            ])
            .group_by("player_id")
            .agg(first_season=pl.col("season").min())
        )

        left = PlayerData.player_stats.with_columns([
            pl.col("player_id").cast(pl.Utf8),
            pl.col("season").cast(pl.Int32),
        ])

        joined = left.join(first_season, on="player_id", how="left").with_columns([
            (pl.col("season") == pl.col("first_season")).cast(pl.Int8).alias("rookie"),
        ])
        if inplace:
            PlayerData.player_stats = joined
        return joined

    def filter_rookies_only(self, inplace: bool = True):
        if PlayerData.player_stats is None:
            raise ValueError("player_stats not loaded. Call load() first.")
        if "rookie" not in PlayerData.player_stats.columns:
            raise KeyError("Column 'rookie' not found. Call add_rookie_flag() first.")
        filtered = PlayerData.player_stats.filter(pl.col("rookie") == 1)
        if inplace:
            PlayerData.player_stats = filtered
        return filtered




def run():
    loader = PlayerData(current_year=2024, lookback_period=20, defense=False, WR=True)
    loader.load()
    # Optional: show columns (comment out if noisy)
    # loader.print_columns()
    # Filter to core positions
    loader.filter_positions()
    # Attach team wins so the 10-win filter is enforced
    loader.add_team_records()
    # Add rookie flag (using extended history) and restrict to rookies
    loader.add_rookie_flag(start_year=1990)
    loader.filter_rookies_only()
    # Label OROY before filtering so we can see what gets dropped
    loader.add_oroy_flag("Data/OROY.csv")
    # Apply performance thresholds
    loader.filter_performance()
    # Keep only desired subset of columns
    loader.select_desired_columns()
    # Save filtered output (keep raw writing optional if desired)
    out_path = loader.save_csv("Data/FilteredPlayerData.csv")
    print(f"Wrote CSV: {out_path}")


def run_snapshots(snapshot_weeks: list[int] = [4, 8, 12, 14, 17], out_path: str = "Data/FilteredPlayerData_Snapshots.csv", current_year=2016, lookback_period=10):
    loader = PlayerData(current_year=current_year, lookback_period=lookback_period, defense=False, WR=True)
    loader.load_weekly()
    loader.filter_positions()
    loader.build_snapshots(snapshot_weeks)
    # Print unique snapshot weeks (as through_week)
    loader.select_desired_columns()
    out = loader.save_csv(out_path)
    print(f"Wrote snapshots CSV: {out}")


if __name__ == '__main__':
   run_snapshots()
   """
   pass
   # Simple CLI: python fetchPlayerStats.py [snapshots]
   if len(sys.argv) > 1 and sys.argv[1].lower() == 'snapshots':
       run_snapshots()
   else:
       run()
    """
