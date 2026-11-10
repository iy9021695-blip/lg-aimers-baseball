"""Build the artifact bundle needed by insfeat.add_expected().

Everything here is derived from the merged train x TrackMan table over seasons
STRICTLY EARLIER than the season being predicted, plus the count->type lift,
which involves no target at all.
"""
from __future__ import annotations
import os
import numpy as np, pandas as pd

WORK = os.environ.get("WORK_DIR", "/tmp/work")
# Preserve the original R-derived control-rate and pitcher tables.  Only the
# count lift comes from the expanded merge, so this fix changes one thing at a
# time and remains comparable to the validated mexp member.
MERGED = os.environ.get("EXPECT_MERGED", os.path.join(WORK, "merged_pitch.parquet"))
MERGED_ALL = os.environ.get("EXPECT_MERGED_ALL",
                            os.path.join(WORK, "merged_pitch_all.parquet"))
TYPES = ["fastball", "breaking", "offspeed"]
SHRINK = 200.0


def _mix_and_lift(m: pd.DataFrame) -> tuple[dict, dict]:
    """Return pitch mix and count lift for one population."""
    base = m["pitch_type_group"].value_counts(normalize=True).reindex(TYPES).fillna(0.0)
    tab = pd.crosstab(m["cnt"], m["pitch_type_group"], normalize="index")
    tab = tab.reindex(columns=TYPES, fill_value=0.0)
    den = np.maximum(base.to_numpy(dtype="float64"), 1e-12)
    lift = tab[TYPES] / den
    lift_d = {str(i): [float(v) for v in row]
              for i, row in zip(lift.index, lift.to_numpy())}
    return ({t: float(base[t]) for t in TYPES}, lift_d)


def build(max_season: int) -> dict:
    cols = ["season", "pid", "balls_before", "strikes_before", "pitch_type_group",
            "control_success"]
    m = pd.read_parquet(MERGED, columns=cols)
    m = m[m["pitch_type_group"].isin(TYPES) & (m["season"] <= max_season)].copy()
    m["cnt"] = m["balls_before"].astype(str) + "-" + m["strikes_before"].astype(str)

    typed_cols = ["season", "balls_before", "strikes_before", "pitch_type_group", "lvl"]
    try:
        typed = pd.read_parquet(MERGED_ALL, columns=typed_cols)
    except Exception as exc:
        raise RuntimeError(
            f"{MERGED_ALL} must be the expanded TrackMan merge and contain an R/F 'lvl' column; "
            "run build_map_all.py and eda_merged_all.py first"
        ) from exc
    typed = typed[typed["pitch_type_group"].isin(TYPES)
                  & (typed["season"] <= max_season)
                  & typed["lvl"].isin(["R", "F"])].copy()
    if not {"R", "F"}.issubset(set(typed["lvl"].unique())):
        raise ValueError("expanded TrackMan merge does not contain both R and F pitches")
    typed["cnt"] = (typed["balls_before"].astype(str) + "-"
                    + typed["strikes_before"].astype(str))

    # Keep global entries for backward compatibility, but use the type-specific
    # entries whenever game_type is R or F. F no longer receives the R table.
    base_mix, lift_d = _mix_and_lift(m)
    base_by_type, lift_by_type = {}, {}
    for game_type, part in typed.groupby("lvl", sort=True):
        base_by_type[game_type], lift_by_type[game_type] = _mix_and_lift(part)

    lg = m.groupby("pitch_type_group")["control_success"].mean()
    lg_d = {t: float(lg.get(t, m["control_success"].mean())) for t in TYPES}

    p = m.groupby(["pid", "pitch_type_group"])["control_success"].agg(["count", "sum"]).reset_index()
    p["rate"] = (p["sum"] + p["pitch_type_group"].map(lg_d) * SHRINK) / (p["count"] + SHRINK)
    w = p.pivot(index="pid", columns="pitch_type_group", values="rate")
    for t in TYPES:
        if t not in w:
            w[t] = np.nan
    w = w[TYPES].dropna()
    prate = {str(int(i)): [float(v) for v in row] for i, row in zip(w.index, w.to_numpy())}

    return {"lift": lift_d, "lift_by_game_type": lift_by_type,
            "lg_rate": lg_d, "base_mix": base_mix,
            "base_mix_by_game_type": base_by_type,
            "prate": prate, "max_season": int(max_season)}
