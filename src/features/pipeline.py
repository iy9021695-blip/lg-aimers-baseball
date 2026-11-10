"""Shared train/inference feature pipeline.

The exact same code path builds features for training and for the evaluation
server, driven by an artifact bundle saved at training time, so train/serve skew
is impossible.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

TARGET = "control_success"

INT_CATS = ["game_dayofweek", "pitcher_id", "batter_id", "pitcher_hand",
            "batter_hand", "pitcher_team_id", "batter_team_id"]
STR_CATS = ["top_bottom", "game_type", "base_state", "count_state",
            "hand_matchup", "pitcher_experience_bucket"]
CATS = ["game_dayofweek", "top_bottom", "game_type", "base_state", "pitcher_id",
        "batter_id", "pitcher_hand", "batter_hand", "pitcher_team_id",
        "batter_team_id", "count_state", "hand_matchup", "pitcher_experience_bucket"]

ERA_FEATS = [
    "league_anchor",
    "p_prior_adj", "p_last_adj", "p_log_n_prior", "p_season_gap",
    "p_hist_league_rate", "p_asof_adj", "p_asof_adj_shrunk", "p_expected_now",
    "b_prior_adj", "b_last_adj", "b_log_n_prior", "b_season_gap",
    "b_hist_league_rate", "b_asof_adj", "b_asof_adj_shrunk", "b_expected_now",
    "matchup_logodds", "matchup_prob",
]
SHRUNK_FEATS = [
    "asof_pitcher_middle_rate_shrunk", "asof_pitcher_reverse_rate_shrunk",
    "asof_pitcher_ball_rate_shrunk", "asof_pitcher_strike_rate_shrunk",
    "asof_pitcher_prev1_game_success_rate_adj",
    "asof_pitcher_prev3_game_success_rate_adj",
    "asof_pitcher_prev5_game_success_rate_adj",
]
K_P = K_B = 400.0
K_SHRUNK = 150.0


def logit(p, eps=1e-4):
    p = np.clip(np.asarray(p, dtype="float64"), eps, 1 - eps)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ stage 1
def add_context(df: pd.DataFrame) -> pd.DataFrame:
    df["abs_score_diff"] = df["score_diff_pitcher_team"].abs()
    df["is_tied"] = df["score_diff_pitcher_team"].eq(0).astype("int8")
    df["count_state"] = df["balls_before"].astype(str) + "-" + df["strikes_before"].astype(str)
    df["hand_matchup"] = df["pitcher_hand"].astype(str) + "-" + df["batter_hand"].astype(str)

    cols = ["asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate", "asof_pitcher_offspeed_rate"]
    rates = df[cols]
    valid = df["asof_pitcher_pitchmix_n"].gt(0) & rates.notna().all(axis=1)
    safe = rates.where(valid).clip(lower=1e-12)
    df["pitchmix_effective_types"] = np.exp(-(safe * np.log(safe)).sum(axis=1, min_count=1)).astype("float32")
    df.loc[~valid, "pitchmix_effective_types"] = np.nan

    n = df["asof_pitcher_n"]
    logn = np.log1p(n.clip(lower=0)).astype("float32")
    df["log_pitcher_n"] = logn
    df["pitcher_experience_bucket"] = np.select(
        [n.eq(0), n.le(50), n.le(200), n.le(500), n.le(1000)],
        ["no_history", "very_low", "low", "medium", "high"], default="very_high").astype(str)
    df["no_recorded_history"] = n.eq(0).astype("int8")
    rec = ["asof_pitcher_prev1_game_success_rate", "asof_pitcher_prev3_game_success_rate",
           "asof_pitcher_prev5_game_success_rate"]
    df["recent_history_count"] = df[rec].notna().sum(axis=1).astype("int8")
    df["experience_x_inning"] = (logn * df["inning"]).astype("float32")
    df["experience_x_li"] = (logn * df["li"]).astype("float32")

    # Batch candidate re-verification (see project chat log 2026-08-13): these
    # 7 were the only near-zero/positive-mean survivors from ~70 ridge-screen
    # hypotheses this session, excluding ones that can't be static columns
    # (kNN), aren't deployable (H30 fatigue), or share H43's already-failed
    # "discovered from 2019-2024, tested on the same years" mechanism (F
    # summer variants). Tested together in one full m105 retrain + ablation
    # rather than 7 separate retrains.
    cand_recent1 = df["asof_pitcher_prev1_game_success_rate"]
    cand_recent3 = df["asof_pitcher_prev3_game_success_rate"]
    cand_recent5 = df["asof_pitcher_prev5_game_success_rate"]
    df["cand_recent1_minus_3"] = (cand_recent1 - cand_recent3).astype("float32")
    df["cand_recent1_minus_5"] = (cand_recent1 - cand_recent5).astype("float32")
    df["cand_recent3_minus_5"] = (cand_recent3 - cand_recent5).astype("float32")
    df["cand_risp"] = (df["runner_on_2b"].fillna(0) + df["runner_on_3b"].fillna(0) > 0).astype("int8")
    df["cand_runners_x_li"] = (df["num_runners_on"] * df["li"]).astype("float32")
    df["cand_same_hand"] = (df["pitcher_hand"].astype(str) == df["batter_hand"].astype(str)).astype("int8")
    df["cand_high_li"] = (df["li"] >= 1.32).astype("int8")  # q75 of li over full 2019-2024 history
    return df


# ------------------------------------------------------------------ stage 2
SPECS = (("pitcher_id", "p", "asof_pitcher_n", "asof_pitcher_success_rate"),
         ("batter_id", "b", "asof_batter_n", "asof_batter_success_rate"))


def add_era(df: pd.DataFrame, anchors: dict, tables: dict) -> pd.DataFrame:
    latest = anchors[max(anchors)]
    lg = df["season"].astype("int64").map(anchors).astype("float64").fillna(latest).to_numpy()
    df["league_anchor"] = lg.astype("float32")

    for entity, pre, nc, rc in SPECS:
        k = K_P if pre == "p" else K_B
        t = tables[pre]
        m = df[[entity, "season"]].merge(t, on=[entity, "season"], how="left")
        gv = lambda c: np.nan_to_num(m[c].to_numpy(dtype="float64"))
        n_prior, adj_prior, lgw_prior = gv("n_prior"), gv("adj_prior"), gv("lgw_prior")
        n_last, adj_last = gv("n_last"), gv("adj_last")
        gap = m["season_gap"].to_numpy(dtype="float64")

        df[f"{pre}_prior_adj"] = (adj_prior / (n_prior + k)).astype("float32")
        df[f"{pre}_last_adj"] = (adj_last / (n_last + k)).astype("float32")
        df[f"{pre}_log_n_prior"] = np.log1p(n_prior).astype("float32")
        df[f"{pre}_season_gap"] = gap.astype("float32")

        N = df[nc].to_numpy(dtype="float64")
        n_in = np.clip(N - n_prior, 0.0, None)
        hist = np.where(N > 0, (lgw_prior + n_in * lg) / np.where(N > 0, N, 1.0), np.nan)
        df[f"{pre}_hist_league_rate"] = hist.astype("float32")
        adj = df[rc].to_numpy(dtype="float64") - hist
        df[f"{pre}_asof_adj"] = adj.astype("float32")
        shr = np.nan_to_num(adj) * N / (N + k)
        df[f"{pre}_asof_adj_shrunk"] = shr.astype("float32")
        df[f"{pre}_expected_now"] = (shr + lg).astype("float32")

    lo = logit(lg)
    z = lo + (logit(df["p_expected_now"]) - lo) + (logit(df["b_expected_now"]) - lo)
    df["matchup_logodds"] = z.astype("float32")
    df["matchup_prob"] = (1.0 / (1.0 + np.exp(-z))).astype("float32")
    return df


def add_shrunk(df: pd.DataFrame, gmeans: dict) -> pd.DataFrame:
    lg = df["league_anchor"].to_numpy(dtype="float64")
    N = df["asof_pitcher_n"].to_numpy(dtype="float64")
    for c in ("asof_pitcher_middle_rate", "asof_pitcher_reverse_rate",
              "asof_pitcher_ball_rate", "asof_pitcher_strike_rate"):
        gm = gmeans[c]
        v = np.nan_to_num(df[c].to_numpy(dtype="float64"), nan=gm)
        df[c + "_shrunk"] = ((v * N + gm * K_SHRUNK) / (N + K_SHRUNK)).astype("float32")
    for c in ("asof_pitcher_prev1_game_success_rate",
              "asof_pitcher_prev3_game_success_rate",
              "asof_pitcher_prev5_game_success_rate"):
        df[c + "_adj"] = (df[c].to_numpy(dtype="float64") - lg).astype("float32")
    return df


# ------------------------------------------------------------------ stage 3
def encode_cats(df: pd.DataFrame, str_maps: dict) -> pd.DataFrame:
    for c in STR_CATS:
        mp = str_maps[c]
        df[c] = df[c].astype(str).map(mp).fillna(-1).astype("int32")
    for c in INT_CATS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype("int32")
    return df


def build(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    anchors = {int(k): float(v) for k, v in art["anchors"].items()}
    tables = {k: pd.DataFrame(v) for k, v in art["tables"].items()}
    df = add_context(df)
    df = add_era(df, anchors, tables)
    df = add_shrunk(df, art["gmeans"])
    df = encode_cats(df, art["str_maps"])
    return df
