"""Final training. Run step by step:

    python3 train_final.py artifacts
    python3 train_final.py cat_base
    python3 train_final.py cat_shrunk
    python3 train_final.py lgbm
    python3 train_final.py hgb
    python3 train_final.py depth7
    python3 train_final.py hgb63
"""
from __future__ import annotations
import gc, json, os, pickle, sys, time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))  # src/models -> src -> repo root
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "src", "features"))
sys.path.append(os.path.join(_ROOT, ".venv", "Lib", "site-packages"))
import pyarrow  # noqa: F401
import numpy as np, pandas as pd

import pipeline as P
import insfeat as INS

TRAIN_PARQUET = os.environ.get("TRAIN_PARQUET", "/tmp/train.parquet")
OUT = os.environ.get("FINAL_OUT", "/tmp/final")
TEST_SEASON = int(os.environ.get("TEST_SEASON", 2025))
MAX_TRAIN_SEASON = TEST_SEASON - 1
HALFLIFE = 2.0
# F (Futures/2군) recency half-life, split from R's.  Validated on the m105
# production-capacity retrain gate (2023/2024 holdouts, deterministic 80k
# sample, every arm retrained from scratch so only the weight vector
# differs): halflife=1.0 beat 2.0 (current), 0.5, and 0.3 on ALL/R/F in the
# 2024 fold and on ALL/R/F simultaneously in the 2023 fold too (2.0's own
# fold). Shorter half-lives (0.5/0.3) overcorrect in 2023 specifically,
# because the last available pre-2023 training year (2022) was STILL the old
# F regime (0.709), so weighting it even more heavily makes things worse;
# 1.0 is the only candidate that did not have this failure mode while still
# capturing most of the 2024 F gain from favoring the post-shift 2023 data.
# See reports/v21_hypothesis_validation/f_halflife_gate.json.
F_HALFLIFE = float(os.environ.get("F_HALFLIFE", 1.0))
PROB_OFFSET = float(os.environ.get("PROB_OFFSET", -0.010))
# F (Futures / 2군) and R (1군) drift independently: between 2022 and 2023 the F
# success rate moved -0.236 while R moved -0.001.  Both constants are measured on
# the 2024 holdout at training time; no evaluation-set statistic is involved.
PROB_OFFSET_MEASURED = {"R": -0.010, "F": -0.0145}

# Guardrail.  A per-type offset measured on an ANOMALOUS season is far worse than
# no per-type split at all: fitting on 2023 gives F = -0.185 (the 2023 Futures
# collapse baked into a constant), and carrying that into 2024 scores BSS -587
# where a plain global offset scores 851.  Capping how far a type may deviate from
# the global offset costs nothing in a normal season -- the 2024 deviations are
# R +0.00057 and F -0.00423, both inside the cap -- and removes the tail.
#   fit 2023 -> eval 2024:  no cap -587.0  |  cap 0.005  860.4
#   fit 2024 -> eval 2023:  no cap -623.9  |  cap 0.005 -623.9   (unchanged)
#   fit 2024 -> eval 2024:  no cap  862.2  |  cap 0.005  862.2   (unchanged)
PROB_OFFSET_DEV_CAP = 0.005


def capped_offsets(measured, global_off, cap=PROB_OFFSET_DEV_CAP):
    out = {}
    for t, c in measured.items():
        dev = max(-cap, min(cap, c - global_off))
        out[t] = round(global_off + dev, 6)
        if abs(c - global_off) > cap:
            print(f"WARNING: {t} offset {c:+.5f} deviates {c-global_off:+.5f} from "
                  f"global {global_off:+.5f}; clipped to {out[t]:+.6f}. Check whether "
                  f"the fitting season is anomalous before trusting it.", flush=True)
    return out


PROB_OFFSET_BY_GAME_TYPE = capped_offsets(PROB_OFFSET_MEASURED, PROB_OFFSET)
CAT_SEEDS = [42, 1, 7, 13]

# Heterogeneous bagging.  Averaging k models cuts the variance term by
# (1-rho)/k, so decorrelated members buy more than extra seeds of one config:
# on the 2024 holdout, 5 diverse members beat 4 seeds of a single config.
_DROP = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "drop_lists.json")))
import insfeat as _INS
_EXP = _INS.EXP_FEATS
# CAPACITY=v2 switches to the long/low-lr regime found on 2026-08-06.  Every earlier
# hyperparameter verdict (depth 7 "-17", max_ctr_complexity 2 "-17", l2 30 "-10.4")
# was measured at 35-80 trees, i.e. on a capacity-starved model.  Re-running the
# validation curve at lr 0.06 moved the optimum to ~150 trees and REVERSED the l2
# verdict: l2 30 now beats l2 10 by a clear margin.
#   seed 42:  822.3 -> 868.1   |   seed 1:  848.7 -> 853.9   (both positive)
_V2 = os.environ.get("CAPACITY", "v1") == "v2"
if _V2:
    MEMBERS = {
        "m105": dict(drop=_EXP, params=dict(iterations=150, learning_rate=0.06,
                                            l2_leaf_reg=30), seeds=[42, 1, 7, 13]),
        "m080": dict(drop=_DROP["drop25"] + _EXP,
                     params=dict(iterations=150, learning_rate=0.06, l2_leaf_reg=30),
                     seeds=[5, 23]),
        "m065": dict(drop=_DROP["drop40"] + _EXP,
                     params=dict(iterations=150, learning_rate=0.06, l2_leaf_reg=30),
                     seeds=[11, 29]),
        # kept faster than the others so the members stay decorrelated (1.2절)
        "mfast": dict(drop=_EXP, params=dict(iterations=110, learning_rate=0.10,
                                             l2_leaf_reg=30), seeds=[17, 31]),
        "mexp": dict(drop=[], params=dict(iterations=110, learning_rate=0.10,
                                          l2_leaf_reg=30), seeds=[37, 41]),
    }
else:
    MEMBERS = {
        "m105": dict(drop=_EXP, params={}, seeds=[42, 1, 7, 13]),
        "m080": dict(drop=_DROP["drop25"] + _EXP, params={}, seeds=[5, 23]),
        "m065": dict(drop=_DROP["drop40"] + _EXP, params={}, seeds=[11, 29]),
        "mfast": dict(drop=_EXP, params=dict(iterations=60, learning_rate=0.15), seeds=[17, 31]),
        # the only member that sees the predicted-pitch-type features
        "mexp": dict(drop=[], params=dict(iterations=70, learning_rate=0.15), seeds=[37, 41]),
    }
# HistGB's deliberately different failure mode is valuable even though its solo
# score is lower.  The 2024 half/half OOF weight fit was flat over hgb=.16-.36;
# this interior point scored +18.3 over the old two-way production blend.
# Set FINAL_BLEND=two_way only to reproduce the pre-HistGB artifact.
_BLEND_MODE = os.environ.get("FINAL_BLEND", "hgb")
if _BLEND_MODE == "hgb":
    BLEND = {"cat": 0.74, "lgbm": 0.02, "hgb": 0.24}
elif _BLEND_MODE == "two_way":
    BLEND = {"cat": 0.90, "lgbm": 0.10}
else:
    raise ValueError(f"unknown FINAL_BLEND={_BLEND_MODE!r}; use 'hgb' or 'two_way'")

# Per-game_type blend weight.  The offset was already split by type but the blend
# weight was not, and the optimum differs by 4-5x: on the 2024 holdout R peaks at
# 0.06-0.08 and F at 0.28-0.35.  F has far fewer pitches per pitcher, so CatBoost's
# ordered target statistics on `pitcher_id` are weak there and LightGBM -- which
# leans on the asof_* aggregates instead -- deserves more of the vote.
#   fixed (R .07 / F .30) on 2024:  884.5 -> 887.3  (+2.9)
#   weights themselves fitted out-of-fold (half/half, swapped):     +2.6
#   control, global weight refit out-of-fold:                       +0.0
# The control matters: refitting a single global weight buys nothing, so the gain
# is the type split and not the refit.  `code/blendw.py` reproduces all three.
BLEND_WEIGHT_MEASURED = {"R": 0.07, "F": 0.30}
# Same guardrail logic as PROB_OFFSET_DEV_CAP: a weight measured on an anomalous
# season is worse than no split at all.  The 2024 F deviation is +0.20, inside the
# cap, so today's numbers are unchanged -- this is a pure tail guard.
BLEND_WEIGHT_DEV_CAP = 0.25


def capped_blend(measured, base_blend, cap=BLEND_WEIGHT_DEV_CAP):
    """Per-type {cat, lgbm} weights, each type's lgbm share clipped to within
    `cap` of the global one."""
    g = float(base_blend["lgbm"])
    out = {}
    for t, w in measured.items():
        c = float(np.clip(w, g - cap, g + cap))
        if abs(w - g) > cap:
            print(f"WARNING: {t} blend weight {w:.3f} deviates {w-g:+.3f} from global "
                  f"{g:.3f}; clipped to {c:.3f}. Check whether the fitting season is "
                  f"anomalous before trusting it.", flush=True)
        out[t] = {"cat": round(1.0 - c, 6), "lgbm": round(c, 6)}
    return out


# The measured R/F weights are a two-way CatBoost/LightGBM surface.  Applying
# them unchanged after adding HistGB would be an unvalidated extrapolation, so
# the production 3-way blend uses its validated global weights.  The two-way
# reproduction keeps the +2.8 type split.
BLEND_BY_GAME_TYPE = (capped_blend(BLEND_WEIGHT_MEASURED, BLEND)
                      if _BLEND_MODE == "two_way" else {})

# Seven-member type-specific stack. These weights are the mean of an
# eight-fold leave-one-month-out fit on the 2024 holdout, with an L2 penalty of
# 3e-4 toward the current global blend. The month split is deliberately stricter
# than a random row split: it retained +1.7 BSS while keeping fold weights stable.
# Every row is still predicted independently; game_type only chooses one of two
# fixed, training-time weight vectors.
MEMBER_BLEND_BY_GAME_TYPE = ({
    "R": {"cat_m105": 0.15991130, "cat_m080": 0.16687861,
          "cat_m065": 0.15549071, "cat_mfast": 0.17867513,
          "cat_mexp": 0.10222110, "lgbm": 0.01325360, "hgb": 0.22356954},
    "F": {"cat_m105": 0.15044693, "cat_m080": 0.01187507,
          "cat_m065": 0.08081848, "cat_mfast": 0.05919922,
          "cat_mexp": 0.28797861, "lgbm": 0.24486627, "hgb": 0.16481541},
} if _BLEND_MODE == "hgb" else {})

for _game_type, _weights in MEMBER_BLEND_BY_GAME_TYPE.items():
    if not np.isclose(sum(_weights.values()), 1.0, atol=1e-6):
        raise ValueError(f"member blend weights for {_game_type} do not sum to one")

# Four Futures count states have stable, materially different member rankings.
# These are means of eight leave-one-month-out fits with L2=1e-3.  Only count
# states with positive OOF contribution are retained; all others use the normal
# F weights.  Forward month splits were neutral when thin and positive once the
# fit sample crossed the guardrail.
MEMBER_BLEND_BY_F_COUNT = ({
    "1-0": {"cat_m105": 0.00038878, "cat_m080": 0.0,
            "cat_m065": 0.0, "cat_mfast": 0.0,
            "cat_mexp": 0.25702087, "lgbm": 0.48616723, "hgb": 0.25642312},
    "1-1": {"cat_m105": 0.21197931, "cat_m080": 0.00319360,
            "cat_m065": 0.10263238, "cat_mfast": 0.12338393,
            "cat_mexp": 0.38095977, "lgbm": 0.17785101, "hgb": 0.0},
    "1-2": {"cat_m105": 0.19954086, "cat_m080": 0.0,
            "cat_m065": 0.23293138, "cat_mfast": 0.00157711,
            "cat_mexp": 0.41400664, "lgbm": 0.15194401, "hgb": 0.0},
    "2-2": {"cat_m105": 0.09157199, "cat_m080": 0.00983658,
            "cat_m065": 0.05239660, "cat_mfast": 0.02294241,
            "cat_mexp": 0.14611633, "lgbm": 0.52956932, "hgb": 0.14756676},
} if _BLEND_MODE == "hgb" else {})
for _count, _weights in MEMBER_BLEND_BY_F_COUNT.items():
    if not np.isclose(sum(_weights.values()), 1.0, atol=1e-6):
        raise ValueError(f"F count weights for {_count} do not sum to one")

# A depth-7 CatBoost model captures interactions that the depth-6 production
# bag misses.  It is blended *after* the seven-member stack so the stable v14
# weights remain fixed.  Leave-one-month-out validation on 2024 selected R=.34
# (fold optima .22-.41, +2.2 BSS); F consistently selected zero.
DEPTH7_BLEND_BY_GAME_TYPE = ({"R": 0.34, "F": 0.0}
                             if _BLEND_MODE == "hgb" else {})
DEPTH7_SEED = 19
DEPTH7_PARAMS = dict(iterations=150, depth=7, learning_rate=0.06,
                     l2_leaf_reg=30)
if any(not 0.0 <= value <= 1.0
       for value in DEPTH7_BLEND_BY_GAME_TYPE.values()):
    raise ValueError("depth7 blend weights must be in [0, 1]")

CAT_PARAMS = dict(iterations=75, depth=6, learning_rate=0.12, l2_leaf_reg=10,
                  bootstrap_type="Bayesian", bagging_temperature=0.5,
                  random_strength=0.5, boost_from_average=False,
                  leaf_estimation_iterations=10, max_ctr_complexity=1,
                  one_hot_max_size=2, loss_function="Logloss",
                  eval_metric="BrierScore", verbose=0,
                  thread_count=int(os.environ.get("MODEL_THREADS", 2)),
                  random_seed=42)
LGB_PARAMS = dict(objective="binary", metric="", learning_rate=0.06, num_leaves=31,
                  min_data_in_leaf=2000, feature_fraction=0.7, bagging_fraction=0.7,
                  bagging_freq=1, lambda_l2=20.0, cat_smooth=200.0, cat_l2=50.0,
                  min_data_per_group=500, max_cat_threshold=32, verbose=-1,
                  num_threads=int(os.environ.get("MODEL_THREADS", 2)), seed=42)
LGB_ROUNDS = 120
HGB_PARAMS = dict(
    learning_rate=0.12,
    max_iter=int(os.environ.get("HGB_ROUNDS", 80)),
    max_leaf_nodes=31,
    min_samples_leaf=500,
    l2_regularization=20.0,
    max_bins=255,
    early_stopping=False,
    random_state=42,
)
# A wider-leaf HistGB has lower standalone accuracy but a useful residual mode
# after the v15 depth-7 blend.  Its R weight was positive in every held-out
# month (.07-.12); F was unstable and is fixed to zero.
HGB63_PARAMS = dict(HGB_PARAMS)
HGB63_PARAMS.update(max_iter=60, max_leaf_nodes=63)

# ---------------------------------------------------------------- smoke hook
# SMOKE_ITERS=n 이면 모든 모델의 트리 수를 n 으로 낮춘다.  파이프라인 배선
# (아티팩트 -> 멤버 -> 번들 -> 추론 -> 덤프)만 몇 분 안에 검증하기 위한 것이고,
# 이 상태로 나온 확률은 **버려야 한다**.  운영/OOF 실행에서는 절대 설정하지 말 것.
_SMOKE = int(os.environ.get("SMOKE_ITERS", "0"))
if _SMOKE > 0:
    print(f"*** SMOKE_ITERS={_SMOKE} — 배선 검증 전용. 예측값을 쓰지 마시오. ***",
          flush=True)
    for _spec in MEMBERS.values():
        _spec["params"] = dict(_spec["params"], iterations=_SMOKE)
    DEPTH7_PARAMS = dict(DEPTH7_PARAMS, iterations=_SMOKE)
    LGB_ROUNDS = _SMOKE
    HGB_PARAMS = dict(HGB_PARAMS, max_iter=_SMOKE)
    HGB63_PARAMS = dict(HGB63_PARAMS, max_iter=_SMOKE)
HGB63_BLEND_BY_GAME_TYPE = ({"R": 0.10, "F": 0.0}
                            if _BLEND_MODE == "hgb" else {})

# Direct residual weights for the one stable row-level segment found after v16.
# For R pitches to batter_hand=2, depth7 and HGB63 both carry much more signal.
# Leave-one-month-out gain was +2.65 BSS, fold weights were tight, and every
# forward month split remained positive.  Other rows retain the v16 sequence.
RESIDUAL_BLEND_BY_BATTER_HAND = ({
    "R": {
        "2": {"cat_depth7": 0.65468636, "hgb63": 0.19531364},
    },
} if _BLEND_MODE == "hgb" else {})
for _type, _hands in RESIDUAL_BLEND_BY_BATTER_HAND.items():
    for _hand, _weights in _hands.items():
        if any(not 0.0 <= value <= 1.0 for value in _weights.values()):
            raise ValueError("residual blend weights must be in [0, 1]")
        if sum(_weights.values()) > 1.0 + 1e-9:
            raise ValueError("residual blend weights must sum to at most one")


# ------------------------------------------------------------------ artifacts
def season_rates(df):
    return df.groupby("season")[P.TARGET].mean().astype("float64").to_dict()


def entity_future_table(df, srates, entity, season):
    """Aggregates over a player's ENTIRE recorded history, used for the unseen
    future season (everything in train.csv is strictly past relative to 2025)."""
    lgcol = df["season"].map(srates).astype("float64")
    g = df.groupby(entity).agg(cnt=(P.TARGET, "count"), s=(P.TARGET, "sum"))
    g["lgw_prior"] = lgcol.groupby(df[entity]).sum()
    last = df.groupby(entity)["season"].max()
    g["last_season"] = last
    ls = df[df["season"].to_numpy() == df[entity].map(last).to_numpy()]
    lsg = ls.groupby(entity).agg(n_last=(P.TARGET, "count"), s_last=(P.TARGET, "sum"))
    lsg["lg_last"] = ls["season"].map(srates).groupby(ls[entity]).sum()
    g = g.join(lsg)
    out = pd.DataFrame({entity: g.index.astype("int32")})
    out["season"] = np.int32(season)
    out["n_prior"] = g["cnt"].to_numpy(dtype="float64")
    out["adj_prior"] = g["s"].to_numpy(dtype="float64") - g["lgw_prior"].to_numpy(dtype="float64")
    out["lgw_prior"] = g["lgw_prior"].to_numpy(dtype="float64")
    out["n_last"] = g["n_last"].fillna(0).to_numpy(dtype="float64")
    out["adj_last"] = (g["s_last"].fillna(0) - g["lg_last"].fillna(0)).to_numpy(dtype="float64")
    out["season_gap"] = float(season) - g["last_season"].to_numpy(dtype="float64")
    return out


def entity_past_table(df, srates, entity):
    """Per-(entity, season) STRICTLY-PAST aggregates, for the training rows."""
    g = (df.groupby([entity, "season"])[P.TARGET].agg(["count", "sum"])
           .reset_index().sort_values([entity, "season"]))
    g["lg"] = g["season"].map(srates).astype("float64")
    g["adj_sum"] = g["sum"] - g["lg"] * g["count"]
    g["lg_sum"] = g["lg"] * g["count"]
    grp = g.groupby(entity, sort=False)
    out = g[[entity, "season"]].copy()
    out["n_prior"] = grp["count"].cumsum().to_numpy() - g["count"].to_numpy()
    out["adj_prior"] = grp["adj_sum"].cumsum().to_numpy() - g["adj_sum"].to_numpy()
    out["lgw_prior"] = grp["lg_sum"].cumsum().to_numpy() - g["lg_sum"].to_numpy()
    out["n_last"] = grp["count"].shift(1).fillna(0.0).to_numpy()
    out["adj_last"] = grp["adj_sum"].shift(1).fillna(0.0).to_numpy()
    out["season_gap"] = (g["season"].to_numpy() - grp["season"].shift(1).to_numpy()).astype("float64")
    return out.reset_index(drop=True)


def step_artifacts():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_parquet(TRAIN_PARQUET)
    df = df[df["season"] <= MAX_TRAIN_SEASON].reset_index(drop=True)
    srates = season_rates(df)
    seasons = sorted(srates)
    anchors = {s: srates[s - 1] if (s - 1) in srates else srates[seasons[0]] for s in seasons}
    anchors[TEST_SEASON] = srates[max(seasons)]

    # tables consumed at inference time (2025 rows only)
    serve_tables = {pre: entity_future_table(df, srates, ent, TEST_SEASON)
                    for ent, pre, _, _ in P.SPECS}
    # tables used to build the training matrix
    train_tables = {pre: entity_past_table(df, srates, ent) for ent, pre, _, _ in P.SPECS}

    ctx = P.add_context(df.copy())
    str_maps = {c: {v: i for i, v in enumerate(sorted(ctx[c].astype(str).unique()))}
                for c in P.STR_CATS}
    gmeans = {c: float(np.nanmean(df[c].to_numpy(dtype="float64")))
              for c in ("asof_pitcher_middle_rate", "asof_pitcher_reverse_rate",
                        "asof_pitcher_ball_rate", "asof_pitcher_strike_rate")}

    import expect_art
    const = dict(target_mean=float(df[P.TARGET].mean()),
                 global_rate={c: float(np.nanmean(df[c].to_numpy("float64")))
                              for c in ("asof_pitcher_success_rate", "asof_batter_success_rate")},
                 expect=expect_art.build(MAX_TRAIN_SEASON))
    ins_serve = {
        "p": INS.serve_table(df, "pitcher_id", "asof_pitcher_n", INS.P_RATES),
        "b": INS.serve_table(df, "batter_id", "asof_batter_n", INS.B_RATES),
    }

    art = dict(anchors={str(k): float(v) for k, v in anchors.items()},
               ins_const=const,
               ins_tables={k: v.to_dict("list") for k, v in ins_serve.items()},
               srates={str(k): float(v) for k, v in srates.items()},
               gmeans=gmeans, str_maps=str_maps,
               tables={k: v.to_dict("list") for k, v in serve_tables.items()},
               test_season=TEST_SEASON, halflife=HALFLIFE,
               prob_offset=PROB_OFFSET,
               prob_offset_by_game_type=PROB_OFFSET_BY_GAME_TYPE,
               prob_offset_dev_cap=PROB_OFFSET_DEV_CAP,
               blend=BLEND, blend_by_game_type=BLEND_BY_GAME_TYPE,
               member_blend_by_game_type=MEMBER_BLEND_BY_GAME_TYPE,
               member_blend_by_f_count=MEMBER_BLEND_BY_F_COUNT,
               depth7_blend_by_game_type=DEPTH7_BLEND_BY_GAME_TYPE,
               depth7_seed=DEPTH7_SEED,
               hgb63_blend_by_game_type=HGB63_BLEND_BY_GAME_TYPE,
               residual_blend_by_batter_hand=RESIDUAL_BLEND_BY_BATTER_HAND,
               blend_weight_dev_cap=BLEND_WEIGHT_DEV_CAP,
               cat_seeds=CAT_SEEDS, members=list(MEMBERS))
    json.dump(art, open(f"{OUT}/artifacts.json", "w"))

    # training matrix
    art_train = dict(art)
    art_train["tables"] = {k: v.to_dict("list") for k, v in train_tables.items()}
    X = P.build(ctx, art_train)
    ins = INS.build(df, INS.train_state(df, "pitcher_id", "asof_pitcher_n", INS.P_RATES),
                    INS.train_state(df, "batter_id", "asof_batter_n", INS.B_RATES), const)
    X = pd.concat([X.reset_index(drop=True), ins.reset_index(drop=True)], axis=1)
    X.drop(columns=["row_id"], inplace=True)
    for c in X.columns:
        if X[c].dtype == np.float64:
            X[c] = X[c].astype("float32")
    X.to_parquet(f"{OUT}/train_matrix.parquet", index=False)
    cols = [c for c in X.columns if c != P.TARGET]
    json.dump(cols, open(f"{OUT}/all_cols.json", "w"))
    print("artifacts ok", X.shape, "anchors", anchors, flush=True)


def feature_list(cols, mode):
    base = [c for c in cols if c not in P.ERA_FEATS and c not in P.SHRUNK_FEATS
            and c not in INS.FEATS and c not in INS.EXP_FEATS]
    # The LightGBM member deliberately does NOT get the in-season features.  Giving
    # them to it makes it more accurate standalone (BSS 576 -> 725) but raises its
    # correlation with the CatBoost core from 0.742 to 0.871, and the blend loses
    # more from the lost decorrelation than it gains from the accuracy.
    return {"cat_base": base + INS.FEATS + INS.EXP_FEATS,
            "cat_shrunk": base + P.SHRUNK_FEATS + INS.FEATS,
            "lgbm": base + P.ERA_FEATS + P.SHRUNK_FEATS}[mode]


def load_matrix(mode):
    cols = json.load(open(f"{OUT}/all_cols.json"))
    feats = feature_list(cols, mode)
    read_cols = list(dict.fromkeys(feats + [P.TARGET, "season", "game_type"]))
    df = pd.read_parquet(f"{OUT}/train_matrix.parquet", columns=read_cols)
    y = df[P.TARGET].to_numpy(dtype="float32")
    age = (TEST_SEASON - 1 - df["season"].to_numpy(dtype="float64"))
    f_code = json.load(open(f"{OUT}/artifacts.json"))["str_maps"]["game_type"]["F"]
    is_f = df["game_type"].to_numpy() == f_code
    halflife = np.where(is_f, F_HALFLIFE, HALFLIFE)
    w = np.power(0.5, age / halflife).astype("float32")
    if "game_type" not in feats:
        df = df.drop(columns=["game_type"])
    return df, feats, y, w


def step_member(name):
    """Train one heterogeneous bagging member (feature subset + param override)."""
    from catboost import CatBoostClassifier, Pool
    spec = MEMBERS[name]
    df, feats, y, w = load_matrix("cat_base")
    drop = set(spec["drop"])
    feats = [f for f in feats if f not in drop]
    cat_idx = [feats.index(c) for c in P.CATS if c in feats]
    pool = Pool(df[feats], y, cat_features=cat_idx, weight=w)
    del df; gc.collect()
    json.dump(feats, open(f"{OUT}/{name}_feats.json", "w"))
    params = dict(CAT_PARAMS); params.update(spec["params"])
    for s in spec["seeds"]:
        path = f"{OUT}/{name}_s{s}.cbm"
        if os.path.exists(path):
            print(f"{name} seed {s}: cached", flush=True)
            continue
        t = time.time()
        p = dict(params); p["random_seed"] = int(s)
        m = CatBoostClassifier(**p)
        m.fit(pool)
        m.save_model(path)
        print(f"{name} seed {s}: {len(feats)} feats, {m.tree_count_} trees, "
              f"{time.time()-t:.1f}s", flush=True)
        del m; gc.collect()


def step_cat(mode, seeds=None):
    """Seed bagging: single-seed Brier varies by ~2.4e-5 on the 2024 holdout, so
    averaging several seeds is worth more than any remaining feature work."""
    from catboost import CatBoostClassifier, Pool
    df, feats, y, w = load_matrix(mode)
    cat_idx = [feats.index(c) for c in P.CATS if c in feats]
    pool = Pool(df[feats], y, cat_features=cat_idx, weight=w)
    del df; gc.collect()
    json.dump(feats, open(f"{OUT}/{mode}_feats.json", "w"))
    for s in (seeds or CAT_SEEDS):
        path = f"{OUT}/{mode}_s{s}.cbm"
        if os.path.exists(path):
            print(f"{mode} seed {s}: cached", flush=True)
            continue
        t = time.time()
        p = dict(CAT_PARAMS); p["random_seed"] = int(s)
        m = CatBoostClassifier(**p)
        m.fit(pool)
        m.save_model(path)
        print(f"{mode} seed {s} trained in {time.time()-t:.1f}s, trees={m.tree_count_}",
              flush=True)
        del m; gc.collect()


def step_depth7():
    """Train the validated depth-7 residual-diversity member.

    It uses the same features as m105, allowing the holdout experiment to
    isolate tree depth rather than conflate structure and feature changes.
    """
    from catboost import CatBoostClassifier, Pool
    df, feats, y, w = load_matrix("cat_base")
    feats = [f for f in feats if f not in set(MEMBERS["m105"]["drop"])]
    cat_idx = [feats.index(c) for c in P.CATS if c in feats]
    pool = Pool(df[feats], y, cat_features=cat_idx, weight=w)
    del df; gc.collect()
    json.dump(feats, open(f"{OUT}/depth7_feats.json", "w"))
    path = f"{OUT}/depth7_s{DEPTH7_SEED}.cbm"
    if os.path.exists(path):
        print(f"depth7 seed {DEPTH7_SEED}: cached", flush=True)
        return
    params = dict(CAT_PARAMS)
    params.update(DEPTH7_PARAMS)
    params["random_seed"] = DEPTH7_SEED
    t = time.time()
    model = CatBoostClassifier(**params)
    model.fit(pool)
    model.save_model(path)
    print(f"depth7 seed {DEPTH7_SEED}: {len(feats)} feats, "
          f"{model.tree_count_} trees, {time.time()-t:.1f}s", flush=True)


def step_lgbm():
    import lightgbm as lgb
    df, feats, y, w = load_matrix("lgbm")
    cats = [c for c in P.CATS if c in feats]
    cat_levels = {}
    for c in cats:
        lv = sorted(pd.unique(df[c]))
        cat_levels[c] = [int(v) for v in lv]
        df[c] = pd.Categorical(df[c], categories=lv)
    d = lgb.Dataset(df[feats], y, weight=w, categorical_feature=cats)
    del df; gc.collect()
    t = time.time()
    m = lgb.train(LGB_PARAMS, d, num_boost_round=LGB_ROUNDS)
    m.save_model(f"{OUT}/lgbm.txt")
    json.dump(feats, open(f"{OUT}/lgbm_feats.json", "w"))
    json.dump(cat_levels, open(f"{OUT}/lgbm_cat_levels.json", "w"))
    print(f"lgbm trained in {time.time()-t:.1f}s", flush=True)


def step_hgb():
    """Train the intentionally underfit HistGradientBoosting stack member.

    High-cardinality IDs remain numeric because HistGB only accepts categorical
    features with <=255 levels.  That limitation is intentional: it forces this
    member to lean on asof aggregates instead of CatBoost-like ID target stats.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    df, feats, y, w = load_matrix("lgbm")
    card = {c: int(df[c].nunique()) for c in P.CATS if c in feats}
    cat_mask = [c in P.CATS and card.get(c, 999) <= 255 for c in feats]
    t = time.time()
    m = HistGradientBoostingClassifier(categorical_features=cat_mask, **HGB_PARAMS)
    m.fit(df[feats], y, sample_weight=w)
    with open(f"{OUT}/hgb.pkl", "wb") as f:
        pickle.dump(m, f, protocol=pickle.HIGHEST_PROTOCOL)
    json.dump(feats, open(f"{OUT}/hgb_feats.json", "w"))
    json.dump(cat_mask, open(f"{OUT}/hgb_cat_mask.json", "w"))
    print(f"hgb trained in {time.time()-t:.1f}s, iterations={m.n_iter_}, "
          f"categorical={sum(cat_mask)}/{len(feats)}", flush=True)


def step_hgb63():
    """Train the wider-leaf residual member selected by month OOF."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    df, feats, y, w = load_matrix("lgbm")
    card = {c: int(df[c].nunique()) for c in P.CATS if c in feats}
    cat_mask = [c in P.CATS and card.get(c, 999) <= 255 for c in feats]
    t = time.time()
    model = HistGradientBoostingClassifier(
        categorical_features=cat_mask, **HGB63_PARAMS
    )
    model.fit(df[feats], y, sample_weight=w)
    with open(f"{OUT}/hgb63.pkl", "wb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    json.dump(feats, open(f"{OUT}/hgb63_feats.json", "w"))
    print(f"hgb63 trained in {time.time()-t:.1f}s, iterations={model.n_iter_}, "
          f"categorical={sum(cat_mask)}/{len(feats)}", flush=True)


if __name__ == "__main__":
    s = sys.argv[1]
    if s == "artifacts":
        step_artifacts()
    elif s in MEMBERS:
        step_member(s)
    elif s in ("cat_base", "cat_shrunk"):
        step_cat(s, [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else None)
    elif s == "lgbm":
        step_lgbm()
    elif s == "hgb":
        step_hgb()
    elif s == "depth7":
        step_depth7()
    elif s == "hgb63":
        step_hgb63()
    else:
        raise SystemExit(f"unknown step {s}")
