"""Reusable blend recombination -- reimplements script.py's exact blend
formula (member_by_type / member_by_f_count / residual_by_hand / depth7 and
hgb63 fallback blends / per-type offset) as a pure function over an
in-memory `parts` dict, so candidate member-swaps (including per-game-type
hybrids that can't be expressed as a single model file swap) can be scored
in seconds instead of re-running script.py's full feature+predict pipeline
(~150s/run) each time.

Verified to exactly reproduce script.py's 'final' column when given the
same parts (see verify_recombine() below) -- run it once before trusting
any new hybrid result.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SLOPE = 400_000.0


def bss(y, p):
    return float(SLOPE * (0.25 - np.mean((np.clip(p, 0, 1) - y) ** 2)))


def load_row_meta(data_dir: Path) -> pd.DataFrame:
    """row_id, game_type, batter_hand, count_state -- straight from test.csv,
    no feature engineering needed for these raw columns."""
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    out = pd.DataFrame({
        "row_id": test["row_id"].astype(str),
        "game_type": test["game_type"].astype(str),
        "batter_hand": test["batter_hand"].astype(str),
        "count_state": test["balls_before"].astype(str) + "-" + test["strikes_before"].astype(str),
    })
    return out.set_index("row_id")


def recombine(parts: dict, meta: pd.DataFrame, art: dict) -> np.ndarray:
    """parts: {member_name: np.ndarray}, aligned row-for-row with meta's index order.
    Reimplements script.py lines ~453-549 verbatim."""
    game_type_raw = meta["game_type"]
    batter_hand_raw = meta["batter_hand"]
    count_state_raw = meta["count_state"]
    n = len(meta)
    blend = art["blend"]
    offset = float(art["prob_offset"])
    member_by_type = art.get("member_blend_by_game_type") or {}
    member_by_f_count = art.get("member_blend_by_f_count") or {}
    by_type_blend = art.get("blend_by_game_type") or {}
    depth7_by_type = art.get("depth7_blend_by_game_type") or {}
    hgb63_by_type = art.get("hgb63_blend_by_game_type") or {}

    prob = np.zeros(n, dtype="float64")
    complete_member_blend = (member_by_type and all(
        all(name in parts for name in weights) for weights in member_by_type.values()))
    complete_type_blend = (by_type_blend and all(
        all(name in weights for name in blend) for weights in by_type_blend.values()))

    if complete_member_blend:
        for game_type, weights in member_by_type.items():
            mask = game_type_raw.eq(game_type).to_numpy()
            for name, weight in weights.items():
                prob[mask] += float(weight) * np.asarray(parts[name], dtype="float64")[mask]
        unknown = ~game_type_raw.isin(member_by_type).to_numpy()
        if unknown.any():
            for name, weight in blend.items():
                prob[unknown] += float(weight) * np.asarray(parts[name], dtype="float64")[unknown]
        if member_by_f_count:
            for count_state, weights in member_by_f_count.items():
                mask = (game_type_raw.eq("F") & count_state_raw.eq(str(count_state))).to_numpy()
                if not mask.any():
                    continue
                prob[mask] = 0.0
                for name, weight in weights.items():
                    prob[mask] += float(weight) * np.asarray(parts[name], dtype="float64")[mask]
    elif complete_type_blend:
        for name in blend:
            w = game_type_raw.map({t: float(d[name]) for t, d in by_type_blend.items()}
                                   ).fillna(float(blend[name])).to_numpy("float64")
            prob += w * np.asarray(parts[name], dtype="float64")
    else:
        for name, w in blend.items():
            prob += float(w) * np.asarray(parts[name], dtype="float64")

    residual_by_hand = art.get("residual_blend_by_batter_hand") or {}
    residual_base = prob.copy()
    handled = np.zeros(n, dtype=bool)
    if residual_by_hand:
        for game_type, hands in residual_by_hand.items():
            for batter_hand, weights in hands.items():
                mask = (game_type_raw.eq(game_type) & batter_hand_raw.eq(str(batter_hand))).to_numpy()
                if not mask.any():
                    continue
                direct = residual_base[mask].copy()
                for name, weight in weights.items():
                    direct += float(weight) * (np.asarray(parts[name], dtype="float64")[mask]
                                                - residual_base[mask])
                prob[mask] = direct
                handled[mask] = True
    fallback = ~handled
    if depth7_by_type and fallback.any():
        depth7_weight = game_type_raw.map(depth7_by_type).fillna(0.0).to_numpy("float64")
        prob[fallback] = ((1.0 - depth7_weight[fallback]) * residual_base[fallback]
                          + depth7_weight[fallback] * np.asarray(parts["cat_depth7"], dtype="float64")[fallback])
    if hgb63_by_type and fallback.any():
        hgb63_weight = game_type_raw.map(hgb63_by_type).fillna(0.0).to_numpy("float64")
        prob[fallback] = ((1.0 - hgb63_weight[fallback]) * prob[fallback]
                          + hgb63_weight[fallback] * np.asarray(parts["hgb63"], dtype="float64")[fallback])

    by_type = art.get("prob_offset_by_game_type") or {}
    if by_type:
        off = game_type_raw.map(by_type).fillna(offset).to_numpy("float64")
    else:
        off = np.full(n, offset, dtype="float64")
    prob = np.clip(prob + off, 1e-6, 1 - 1e-6)
    return prob


def verify_recombine(components_path: Path, model_dir: Path) -> float:
    """Sanity check: recombining the parts already stored in a components
    npz (all at their original depth) must reproduce that npz's 'final'
    column. Returns max abs deviation -- should be ~0."""
    d = np.load(components_path, allow_pickle=True)
    art = json.loads((model_dir / "artifacts.json").read_text(encoding="utf-8"))
    meta = pd.DataFrame({
        "row_id": d["row_id"].astype(str),
        "game_type": d["game_type"].astype(str),
    }).set_index("row_id")
    # batter_hand / count_state aren't in the npz -- pull from test.csv, aligned by row_id
    raw_meta = load_row_meta(model_dir.parent / "data")
    meta = meta.join(raw_meta[["batter_hand", "count_state"]])
    parts = {k: d[k] for k in d.files if k not in ("row_id", "game_type", "final")}
    recomputed = recombine(parts, meta, art)
    dev = float(np.max(np.abs(recomputed - d["final"].astype("float64"))))
    print(f"verify_recombine({components_path.name}): max_dev={dev:.8f}")
    return dev


if __name__ == "__main__":
    verify_recombine(ROOT / ".val2024_run" / "components_v16_hgb63.npz", ROOT / ".val2024_run" / "model")
    verify_recombine(ROOT / "oof2023" / "components.npz", ROOT / "oof2023" / "bundle" / "model")
