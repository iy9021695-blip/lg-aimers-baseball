"""Current-season form features, shared by the training and inference paths.

Given the row's own career counters (N, R) and the player's cumulative state at
the START of the current season (n0, R0), the season-to-date numbers are exact
algebra.  Nothing outside the current row + train.csv is consulted.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

SHRINK = 300.0

# asof_pitcher_pitchmix_n == asof_pitcher_n on all 1,475,092 training rows, so the
# pitch-mix rates share the same denominator and need no separate handling.
P_RATES = [("asof_pitcher_success_rate", "success"),
           ("asof_pitcher_middle_rate", "middle"),
           ("asof_pitcher_ball_rate", "ball"),
           ("asof_pitcher_strike_rate", "strike"),
           ("asof_pitcher_reverse_rate", "reverse"),
           ("asof_pitcher_fastball_rate", "fastball"),
           ("asof_pitcher_breaking_rate", "breaking"),
           ("asof_pitcher_offspeed_rate", "offspeed")]
B_RATES = [("asof_batter_success_rate", "success"),
           ("asof_batter_middle_rate", "middle")]

MIX_FEATS = ["p_ins_mix_shift_l1", "p_ins_mix_entropy",
             "fb_x_li", "bk_x_li", "fb_x_three_ball", "fb_x_ball_pressure",
             "bk_x_two_strike", "os_x_two_strike", "bk_x_risp", "fb_x_risp",
             "fb_x_late", "mix_dominant", "mix_fb_minus_bk", "mix_nonfastball",
             "ins_fb_shift", "ins_bk_shift"]

TYPES = ["fastball", "breaking", "offspeed"]
EXP_FEATS = ([f"pn_{t}" for t in TYPES]
             + ["pn_entropy", "pn_fb_shift", "exp_ctrl_league",
                "exp_ctrl_pitcher", "exp_ctrl_gap"])

FEATS = (["p_ins_n", "p_ins_log_n"]
         + sum([[f"p_ins_{s}", f"p_ins_{s}_vs_career"] for _, s in P_RATES], [])
         + ["b_ins_n", "b_ins_log_n"]
         + sum([[f"b_ins_{s}", f"b_ins_{s}_vs_career"] for _, s in B_RATES], [])
         + ["p_ins_success_shrunk", "b_ins_success_shrunk",
            "ins_matchup_logodds", "ins_form_gap", "ins_x_li"]
         + MIX_FEATS)


def _side(df, out, pre, n_col, rates, n0, r0):
    N = df[n_col].to_numpy("float64")
    n_in = np.clip(N - n0, 0.0, None)
    out[f"{pre}_ins_n"] = n_in.astype("float32")
    out[f"{pre}_ins_log_n"] = np.log1p(n_in).astype("float32")
    for col, short in rates:
        R = df[col].to_numpy("float64")
        succ = np.nan_to_num(N * R) - np.nan_to_num(n0 * r0[col])
        rate = np.where(n_in > 0, succ / np.maximum(n_in, 1.0), np.nan)
        out[f"{pre}_ins_{short}"] = rate.astype("float32")
        out[f"{pre}_ins_{short}_vs_career"] = (rate - R).astype("float32")
    return n_in


def add_expected(df: pd.DataFrame, res: pd.DataFrame, art: dict) -> None:
    """Expected control from the PREDICTED pitch-type distribution.

    Pitch type is the largest single driver of control_success (cutter 0.546 vs
    curveball 0.448) and the count dictates selection (89.6% fastball at 3-0).
    The type of the coming pitch is unknowable, but its distribution is not:

        P(type | pitcher, count) ∝ usage(type) x lift(type, count)

    `lift` is pure usage structure (no target); the rates come from earlier
    seasons.  Unlike every static pitcher trait tried in this project, these
    features change from row to row with the count.
    """
    lift_tab = art["lift"]                      # {"0-0": [f, b, o], ...}
    lift_by_type = art.get("lift_by_game_type", {})
    lg_rate = np.array([art["lg_rate"][t] for t in TYPES], dtype="float64")
    base_mix = np.array([art["base_mix"][t] for t in TYPES], dtype="float64")
    base_by_type = art.get("base_mix_by_game_type", {})
    prate = art.get("prate", {})                # {pitcher_id: [f, b, o]}

    cnt = (df["balls_before"].astype(str) + "-" + df["strikes_before"].astype(str)).to_numpy()
    game_type = df["game_type"].astype(str).to_numpy()
    lf = np.array([
        lift_by_type.get(t, lift_tab).get(c, lift_tab.get(c, [1.0, 1.0, 1.0]))
        for t, c in zip(game_type, cnt)
    ], dtype="float64")
    usage = df[[f"asof_pitcher_{t}_rate" for t in TYPES]].to_numpy("float64")
    fallback = np.array([
        [base_by_type.get(t, art["base_mix"])[p] for p in TYPES]
        for t in game_type
    ], dtype="float64") if base_by_type else np.repeat(base_mix[None, :], len(df), axis=0)
    usage = np.where(np.isfinite(usage), usage, fallback)
    w = usage * lf
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    for i, t in enumerate(TYPES):
        res[f"pn_{t}"] = w[:, i].astype("float32")
    safe = np.clip(w, 1e-12, 1)
    res["pn_entropy"] = np.exp(-(safe * np.log(safe)).sum(1)).astype("float32")
    res["pn_fb_shift"] = (w[:, 0] - usage[:, 0]).astype("float32")
    res["exp_ctrl_league"] = (w * lg_rate[None, :]).sum(1).astype("float32")
    pid = df["pitcher_id"].astype("int64").astype(str).to_numpy()
    pr = np.array([prate.get(k, [np.nan] * 3) for k in pid], dtype="float64")
    ok = np.isfinite(pr).all(1)
    res["exp_ctrl_pitcher"] = np.where(ok, (w * np.nan_to_num(pr)).sum(1), np.nan).astype("float32")
    res["exp_ctrl_gap"] = (res["exp_ctrl_pitcher"] - res["exp_ctrl_league"]).astype("float32")


def _lo(p):
    p = np.clip(np.asarray(p, dtype="float64"), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def build(df: pd.DataFrame, p_state: dict, b_state: dict, const: dict) -> pd.DataFrame:
    """`*_state` provide per-row `n0` and `r0[col]` arrays."""
    out = {}
    pn = _side(df, out, "p", "asof_pitcher_n", P_RATES, p_state["n0"], p_state["r0"])
    bn = _side(df, out, "b", "asof_batter_n", B_RATES, b_state["n0"], b_state["r0"])
    res = pd.DataFrame(out)

    for pre, n_in, base_col in (("p", pn, "asof_pitcher_success_rate"),
                                ("b", bn, "asof_batter_success_rate")):
        gm = float(const["global_rate"][base_col])
        r = np.nan_to_num(res[f"{pre}_ins_success"].to_numpy("float64"), nan=gm)
        prior = np.nan_to_num(df[base_col].to_numpy("float64"), nan=gm)
        res[f"{pre}_ins_success_shrunk"] = (
            (r * n_in + prior * SHRINK) / (n_in + SHRINK)).astype("float32")

    g = float(const["target_mean"])
    z = _lo(g) + (_lo(res["p_ins_success_shrunk"]) - _lo(g)) \
              + (_lo(res["b_ins_success_shrunk"]) - _lo(g))
    res["ins_matchup_logodds"] = z.astype("float32")
    res["ins_form_gap"] = (res["p_ins_success_shrunk"] - res["b_ins_success_shrunk"]).astype("float32")
    res["ins_x_li"] = (res["p_ins_success_shrunk"].to_numpy() * df["li"].to_numpy()).astype("float32")
    add_mix(df, res)
    if const.get("expect"):
        add_expected(df, res, const["expect"])
        return res[FEATS + EXP_FEATS]
    return res[FEATS]


def add_mix(df: pd.DataFrame, res: pd.DataFrame) -> None:
    """Pitch-mix tendency, and its interaction with the current situation.

    A pitcher's arsenal only matters conditionally: a breaking-ball pitcher
    behaves differently at 3-0 than at 0-2.  Trees at this depth do not build
    those three-way interactions on their own, so they are supplied explicitly.
    """
    F = df["asof_pitcher_fastball_rate"].to_numpy("float64")
    B = df["asof_pitcher_breaking_rate"].to_numpy("float64")
    O = df["asof_pitcher_offspeed_rate"].to_numpy("float64")
    li = df["li"].to_numpy("float64")
    bb = df["balls_before"].to_numpy("float64")
    ss = df["strikes_before"].to_numpy("float64")
    risp = ((df["runner_on_2b"].to_numpy("float64")
             + df["runner_on_3b"].to_numpy("float64")) > 0).astype("float64")
    inn = df["inning"].to_numpy("float64")

    fi = res["p_ins_fastball"].to_numpy("float64")
    bi = res["p_ins_breaking"].to_numpy("float64")
    oi = res["p_ins_offspeed"].to_numpy("float64")
    l1 = (np.abs(np.nan_to_num(fi) - np.nan_to_num(F))
          + np.abs(np.nan_to_num(bi) - np.nan_to_num(B))
          + np.abs(np.nan_to_num(oi) - np.nan_to_num(O)))
    have = res["p_ins_n"].to_numpy("float64") > 0
    res["p_ins_mix_shift_l1"] = np.where(have, l1, np.nan).astype("float32")
    safe = np.stack([np.clip(np.nan_to_num(x, nan=1e-12), 1e-12, 1) for x in (fi, bi, oi)])
    res["p_ins_mix_entropy"] = np.where(
        have, np.exp(-(safe * np.log(safe)).sum(0)), np.nan).astype("float32")

    res["fb_x_li"] = (F * li).astype("float32")
    res["bk_x_li"] = (B * li).astype("float32")
    res["fb_x_three_ball"] = (F * (bb == 3)).astype("float32")
    res["fb_x_ball_pressure"] = (F * (bb - ss)).astype("float32")
    res["bk_x_two_strike"] = (B * (ss == 2)).astype("float32")
    res["os_x_two_strike"] = (O * (ss == 2)).astype("float32")
    res["bk_x_risp"] = (B * risp).astype("float32")
    res["fb_x_risp"] = (F * risp).astype("float32")
    res["fb_x_late"] = (F * np.clip(inn - 6, 0, None)).astype("float32")
    res["mix_dominant"] = np.max(np.stack([np.nan_to_num(F), np.nan_to_num(B),
                                           np.nan_to_num(O)]), axis=0).astype("float32")
    res["mix_fb_minus_bk"] = (F - B).astype("float32")
    res["mix_nonfastball"] = (B + O).astype("float32")
    res["ins_fb_shift"] = (fi - F).astype("float32")
    res["ins_bk_shift"] = (bi - B).astype("float32")


# ------------------------------------------------------------------ states
def train_state(df: pd.DataFrame, key: str, seq: str, rates) -> dict:
    """State at the player's FIRST pitch of the row's own season."""
    idx = df.groupby([key, "season"])[seq].idxmin()
    cols = [key, "season", seq] + [c for c, _ in rates]
    st = df.loc[idx, cols].rename(columns={seq: "n0"})
    m = df[[key, "season"]].merge(st, on=[key, "season"], how="left")
    return {"n0": np.nan_to_num(m["n0"].to_numpy("float64")),
            "r0": {c: m[c].to_numpy("float64") for c, _ in rates}}


def serve_table(df: pd.DataFrame, key: str, seq: str, rates, target="control_success"):
    """Per-player cumulative state at the END of the training data, i.e. the
    start of the evaluation season."""
    g = df.groupby(key)
    n0 = g.size().rename("n0")
    succ = g[target].sum().rename("succ")
    last_idx = g[seq].idxmax()
    last = df.loc[last_idx, [key, seq] + [c for c, _ in rates]].set_index(key)
    tab = pd.DataFrame({"n0": n0, "succ": succ})
    for c, _ in rates:
        cum = last[seq].to_numpy("float64") * last[c].to_numpy("float64")
        tab[c] = cum / np.maximum(tab["n0"].to_numpy("float64"), 1.0)
    main = [c for c, s in rates if s == "success"][0]
    tab[main] = tab["succ"].to_numpy("float64") / np.maximum(tab["n0"].to_numpy("float64"), 1.0)
    return tab.drop(columns=["succ"]).reset_index()


def serve_state(df: pd.DataFrame, key: str, tab: pd.DataFrame, rates) -> dict:
    m = df[[key]].merge(tab, on=key, how="left")
    return {"n0": np.nan_to_num(m["n0"].to_numpy("float64")),
            "r0": {c: m[c].to_numpy("float64") for c, _ in rates}}
