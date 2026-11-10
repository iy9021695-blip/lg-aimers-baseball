"""Strict walk-forward hierarchical residual LUT on the v36 prediction.

The lookup target is the out-of-fold residual ``y - p_v36``.  A target year
may only use residuals from earlier holdout years.  Tables back off from broad
context to pitcher/opponent/matchup cells with empirical-Bayes shrinkage.

2023 is the tuning fold (history: 2022); the selected configuration is then
frozen and evaluated on 2024 (history: 2022+2023).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool

ROOT = Path(__file__).resolve().parent.parent.parent  # src/models -> src -> repo root
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling modules in src/models
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))  # legacy experiment-utility shims
sys.path.insert(0, str(ROOT / "code"))
import hpo_mfast_r_v33_walkforward as M  # noqa: E402
import recombine_blend as RB  # noqa: E402

REPORT = ROOT / "reports" / "v21_hypothesis_validation"
CACHE_DIR = ROOT / ".work" / "hierarchical_residual_lut_v36"
OUT = REPORT / "hierarchical_residual_lut_v36.json"
YEARS = (2022, 2023, 2024)
SEEDS = (17, 31)
V36_PARAMS = dict(
    M.PROD_MFAST,
    depth=5,
    iterations=188,
    learning_rate=0.06167324452231802,
    l2_leaf_reg=35.102431679168994,
    bagging_temperature=0.7185746383067363,
    random_strength=0.8012245928215087,
)
RAW_COLS = [
    "row_id", "season", "game_type", "pitcher_id", "batter_id",
    "pitcher_hand", "batter_hand", "pitcher_team_id", "batter_team_id",
    "balls_before", "strikes_before", "inning", "li", "num_runners_on",
    "game_month", "control_success",
]

# Broad-to-specific.  Later levels update the posterior from earlier levels.
LEVELS = [
    (["game_type", "game_month"], 5000.0, "month"),
    (["game_type", "pitcher_hand", "batter_hand", "balls_before", "strikes_before"], 2000.0, "hand_count"),
    (["game_type", "pitcher_hand", "batter_hand", "balls_before", "strikes_before",
      "inning_bucket", "num_runners_on", "li_band"], 1000.0, "situation"),
    (["game_type", "pitcher_id"], 500.0, "pitcher"),
    (["game_type", "pitcher_id", "batter_hand", "balls_before", "strikes_before"], 120.0, "pitcher_count"),
    (["game_type", "pitcher_id", "batter_team_id", "balls_before", "strikes_before"], 80.0, "opponent_count"),
    (["game_type", "pitcher_id", "batter_id"], 50.0, "matchup"),
    (["game_type", "pitcher_id", "batter_id", "balls_before", "strikes_before"], 25.0, "matchup_count"),
]
ALPHA_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
GAINS = (0.10, 0.25, 0.50, 0.75, 1.0)
CLIPS = (0.005, 0.010, 0.020, 0.040)
MODES = ("all", "r_only", "f_only")


def bss(y: np.ndarray, p: np.ndarray) -> float:
    return float(400_000.0 * (0.25 - np.mean((np.clip(p, 0, 1) - y) ** 2)))


def score(y: np.ndarray, p: np.ndarray, game_type: np.ndarray) -> dict[str, float]:
    is_r = np.asarray(game_type).astype(str) == "R"
    return {
        "all": bss(y, p),
        "r": bss(y[is_r], p[is_r]),
        "f": bss(y[~is_r], p[~is_r]),
    }


def fit_member(d: dict, params: dict, seed: int, device: str) -> np.ndarray:
    use = dict(params, random_seed=seed)
    if device == "CPU":
        use.pop("devices", None)
        use.update(task_type="CPU", thread_count=8)
    model = CatBoostClassifier(**use)
    model.fit(Pool(
        d["train"][d["mfast_feats"]], d["y_train"],
        cat_features=d["cat_idx"], weight=d["weights"],
    ))
    pred = model.predict_proba(Pool(
        d["valid"][d["mfast_feats"]], cat_features=d["cat_idx"]
    ))[:, 1]
    del model
    gc.collect()
    return M.aligned(d, pred)


def v36_fold(year: int, device: str, rebuild: bool) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"v36_final_{year}_{device.lower()}.npz"
    if path.exists() and not rebuild:
        z = np.load(path, allow_pickle=True)
        return {key: z[key] for key in z.files}

    print(f"[{year}] loading fold", flush=True)
    d = M.load_fold(year)
    print(f"[{year}] fitting production F member", flush=True)
    production = fit_member(d, M.PROD_MFAST, M.SEARCH_SEED, device)
    tuned = []
    for seed in SEEDS:
        print(f"[{year}] fitting v36 R member seed={seed}", flush=True)
        tuned.append(fit_member(d, V36_PARAMS, seed, device))
    tuned_r = np.mean(tuned, axis=0)
    is_r = np.asarray(d["gt"]).astype(str) == "R"
    member = np.where(is_r, tuned_r, production)
    parts = dict(d["parts"])
    parts["cat_mfast"] = member
    final = RB.recombine(parts, d["meta"], d["art"])
    result = {
        "row_id": d["meta"].index.to_numpy(dtype=str),
        "y": np.asarray(d["y"], dtype="float64"),
        "game_type": np.asarray(d["gt"]).astype(str),
        "pred": np.asarray(final, dtype="float64"),
    }
    np.savez_compressed(path, **result)
    print(f"[{year}] v36 score {score(result['y'], result['pred'], result['game_type'])}", flush=True)
    return result


def raw_rows(folds: dict[int, dict]) -> dict[int, pd.DataFrame]:
    raw = pq.read_table(
        ROOT / ".work" / "train.parquet",
        columns=RAW_COLS,
        filters=[("season", "in", sorted(folds))],
    ).to_pandas()
    raw["row_id"] = raw["row_id"].astype(str)
    raw = raw.drop_duplicates("row_id").set_index("row_id")
    out = {}
    for year, fold in folds.items():
        ids = pd.Index(fold["row_id"].astype(str))
        frame = raw.reindex(ids).copy()
        if frame["season"].isna().any():
            raise RuntimeError(f"{year}: raw row alignment failed")
        if not np.array_equal(frame["control_success"].to_numpy("float64"), fold["y"]):
            raise RuntimeError(f"{year}: truth alignment failed")
        frame["pred"] = fold["pred"]
        frame["residual"] = fold["y"] - fold["pred"]
        frame["source_year"] = year
        frame["inning_bucket"] = pd.cut(
            frame["inning"], [-np.inf, 3, 6, 9, np.inf], labels=False
        ).fillna(-1).astype("int8")
        frame["li_band"] = pd.cut(
            frame["li"], [-np.inf, 0.5, 1.0, 2.0, np.inf], labels=False
        ).fillna(-1).astype("int8")
        out[year] = frame.reset_index()
    return out


def centered_residual(hist: pd.DataFrame) -> np.ndarray:
    # Remove fold-level calibration drift; retain only within-year/type pattern.
    means = hist.groupby(["source_year", "game_type"], observed=True)["residual"].transform("mean")
    return hist["residual"].to_numpy("float64") - means.to_numpy("float64")


def lookup_correction(
    history: pd.DataFrame,
    rows: pd.DataFrame,
    target_year: int,
    alpha_scale: float,
    centered: bool,
) -> tuple[np.ndarray, dict]:
    hist = history.copy()
    hist["target"] = centered_residual(hist) if centered else hist["residual"].to_numpy("float64")
    age = np.maximum(target_year - hist["source_year"].to_numpy("float64") - 1.0, 0.0)
    hist["weight"] = np.power(0.5, age / 2.0)
    hist["weighted_target"] = hist["weight"] * hist["target"]
    posterior = np.zeros(len(rows), dtype="float64")
    diagnostics = {}

    if not centered:
        # Raw residual mode is allowed to carry an overall R/F calibration offset.
        levels = [(["game_type"], 10000.0, "global_type"), *LEVELS]
    else:
        levels = LEVELS

    left = rows.reset_index(drop=True).copy()
    left["__order"] = np.arange(len(left))
    for keys, base_alpha, name in levels:
        tab = hist.groupby(keys, observed=True).agg(
            sum_weight=("weight", "sum"),
            sum_target=("weighted_target", "sum"),
            support=("target", "size"),
        ).reset_index()
        joined = left[keys + ["__order"]].merge(tab, on=keys, how="left", sort=False)
        joined = joined.sort_values("__order")
        sum_weight = joined["sum_weight"].fillna(0.0).to_numpy("float64")
        raw = np.divide(
            joined["sum_target"].fillna(0.0).to_numpy("float64"), sum_weight,
            out=np.zeros(len(rows), dtype="float64"), where=sum_weight > 0,
        )
        alpha = base_alpha * alpha_scale
        trust = sum_weight / (sum_weight + alpha)
        posterior = trust * raw + (1.0 - trust) * posterior
        support = joined["support"].fillna(0).to_numpy("int64")
        diagnostics[name] = {
            "coverage": float(np.mean(support > 0)),
            "median_support_covered": float(np.median(support[support > 0])) if np.any(support > 0) else 0.0,
            "mean_trust": float(np.mean(trust)),
        }
    return posterior, diagnostics


def apply_correction(
    frame: pd.DataFrame,
    correction: np.ndarray,
    gain: float,
    clip: float,
    mode: str,
) -> np.ndarray:
    delta = np.clip(correction, -clip, clip) * gain
    if mode == "r_only":
        delta = np.where(frame["game_type"].astype(str).to_numpy() == "R", delta, 0.0)
    elif mode == "f_only":
        delta = np.where(frame["game_type"].astype(str).to_numpy() == "F", delta, 0.0)
    return np.clip(frame["pred"].to_numpy("float64") + delta, 0.0, 1.0)


def evaluate_grid(history: pd.DataFrame, frame: pd.DataFrame, target_year: int) -> dict:
    y = frame["control_success"].to_numpy("float64")
    gt = frame["game_type"].astype(str).to_numpy()
    baseline = score(y, frame["pred"].to_numpy("float64"), gt)
    rows = []
    lookup_diag = {}
    for centered in (True, False):
        for alpha_scale in ALPHA_SCALES:
            correction, diag = lookup_correction(
                history, frame, target_year, alpha_scale, centered
            )
            lookup_diag[f"centered={centered}|alpha={alpha_scale}"] = diag
            for gain in GAINS:
                for clip in CLIPS:
                    for mode in MODES:
                        pred = apply_correction(frame, correction, gain, clip, mode)
                        current = score(y, pred, gt)
                        rows.append({
                            "centered": centered,
                            "alpha_scale": alpha_scale,
                            "gain": gain,
                            "clip": clip,
                            "mode": mode,
                            "all": current["all"],
                            "r": current["r"],
                            "f": current["f"],
                            "d_all": current["all"] - baseline["all"],
                            "d_r": current["r"] - baseline["r"],
                            "d_f": current["f"] - baseline["f"],
                        })
    return {"baseline": baseline, "rows": rows, "lookup_diagnostics": lookup_diag}


def config_key(row: dict) -> tuple:
    return (row["centered"], row["alpha_scale"], row["gain"], row["clip"], row["mode"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("CPU", "GPU"), default="GPU")
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()
    started = time.time()

    folds = {year: v36_fold(year, args.device, args.rebuild_cache) for year in YEARS}
    frames = raw_rows(folds)
    eval_2023 = evaluate_grid(frames[2022], frames[2023], 2023)
    eval_2024 = evaluate_grid(pd.concat([frames[2022], frames[2023]], ignore_index=True), frames[2024], 2024)

    rows23 = eval_2023["rows"]
    rows24 = eval_2024["rows"]
    by24 = {config_key(row): row for row in rows24}
    selected23 = max(rows23, key=lambda row: row["d_all"])
    heldout24 = by24[config_key(selected23)]
    centered23 = [row for row in rows23 if row["centered"]]
    selected23_centered = max(centered23, key=lambda row: row["d_all"])
    heldout24_centered = by24[config_key(selected23_centered)]
    centered_all23 = [
        row for row in centered23 if row["mode"] == "all"
    ]
    selected23_centered_all = max(centered_all23, key=lambda row: row["d_all"])
    heldout24_centered_all = by24[config_key(selected23_centered_all)]
    paired = [(r23, by24[config_key(r23)]) for r23 in rows23]
    stable = [
        {"config": {k: r23[k] for k in ("centered", "alpha_scale", "gain", "clip", "mode")},
         "d_2023": r23["d_all"], "d_2024": r24["d_all"],
         "min_delta": min(r23["d_all"], r24["d_all"]),
         "mean_delta": (r23["d_all"] + r24["d_all"]) / 2.0}
        for r23, r24 in paired if r23["d_all"] > 0 and r24["d_all"] > 0
    ]
    stable.sort(key=lambda row: (row["min_delta"], row["mean_delta"]), reverse=True)

    result = {
        "status": "STRICT_WALKFORWARD_V36",
        "design": "hierarchical empirical-Bayes LUT of prior-fold v36 residuals",
        "anti_leakage": {
            "2023_history": [2022],
            "2024_history": [2022, 2023],
            "tuning_fold": 2023,
            "heldout_fold": 2024,
            "raw_identity_source": ".work/train.parquet",
        },
        "levels": [{"keys": keys, "alpha": alpha, "name": name} for keys, alpha, name in LEVELS],
        "grid": {
            "alpha_scales": ALPHA_SCALES, "gains": GAINS, "clips": CLIPS, "modes": MODES,
        },
        "baseline": {"2023": eval_2023["baseline"], "2024": eval_2024["baseline"]},
        "selected_on_2023": selected23,
        "selected_config_heldout_2024": heldout24,
        "selected_centered_on_2023": selected23_centered,
        "selected_centered_heldout_2024": heldout24_centered,
        "selected_centered_all_on_2023": selected23_centered_all,
        "selected_centered_all_heldout_2024": heldout24_centered_all,
        "best_2024_posthoc": max(rows24, key=lambda row: row["d_all"]),
        "stable_positive_count": len(stable),
        "best_stable_posthoc": stable[0] if stable else None,
        "lookup_diagnostics_selected_2024": eval_2024["lookup_diagnostics"][
            f"centered={selected23['centered']}|alpha={selected23['alpha_scale']}"
        ],
        "elapsed_sec": round(time.time() - started, 1),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
