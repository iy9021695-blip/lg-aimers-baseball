"""Sobol -> TPE search for an R-only mfast replacement on the v33 blend.

Every fold retrains the production mfast control with the same seed and data as
the candidate.  The candidate is used only on R rows; F keeps the control
prediction.  The objective is the worst control-relative R delta over the
2022/2023/2024 walk-forward folds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import insfeat as INS  # noqa: E402
import pipeline as P  # noqa: E402
import recombine_blend as RB  # noqa: E402

DROP_MEMBERS = {"cat_m065", "cat_m080"}
YEARS = (2024, 2023, 2022)
SEARCH_SEED = 17
HALFLIFE, F_HALFLIFE = 2.0, 1.0

FIXED_CAT = dict(
    bootstrap_type="Bayesian",
    boost_from_average=False,
    leaf_estimation_iterations=10,
    max_ctr_complexity=1,
    one_hot_max_size=2,
    loss_function="Logloss",
    eval_metric="BrierScore",
    verbose=0,
    task_type="GPU",
    devices="0",
)
PROD_MFAST = dict(
    FIXED_CAT,
    depth=6,
    iterations=110,
    learning_rate=0.10,
    l2_leaf_reg=30.0,
    bagging_temperature=0.5,
    random_strength=0.5,
)
V33_HGB = dict(
    learning_rate=0.03333230959849711,
    max_iter=167,
    max_leaf_nodes=61,
    min_samples_leaf=324,
    l2_regularization=2.299884329560361,
    max_bins=255,
    early_stopping=False,
)


def bss(y: np.ndarray, p: np.ndarray) -> float:
    return float(400_000.0 * (0.25 - np.mean((np.clip(p, 0, 1) - y) ** 2)))


def drop_weights(member_by_type: dict) -> dict:
    out = {}
    for game_type, weights in member_by_type.items():
        kept = {k: float(v) for k, v in weights.items() if k not in DROP_MEMBERS}
        total = sum(kept.values())
        out[game_type] = {k: v / total for k, v in kept.items()}
    return out


def hgb_features(all_cols: list[str]) -> list[str]:
    base = [
        c for c in all_cols
        if c not in P.ERA_FEATS
        and c not in P.SHRUNK_FEATS
        and c not in INS.FEATS
        and c not in INS.EXP_FEATS
    ]
    return list(dict.fromkeys(base + P.ERA_FEATS + P.SHRUNK_FEATS))


def load_fold(year: int) -> dict:
    if year == 2021:
        out_dir, run_dir = ROOT / "oof2021" / "final", ROOT / "oof2021"
        feature_dir = out_dir
        valid_path = run_dir / "features_2021.parquet"
        comp = np.load(run_dir / "components.npz", allow_pickle=True)
        row_id = comp["row_id"].astype(str)
        truth = pd.read_csv(run_dir / "oof_2021_holdout.csv.gz").set_index("row_id")
        y = truth.loc[row_id, P.TARGET].to_numpy("float64")
        row_meta = RB.load_row_meta(run_dir / "bundle" / "data")
        train_path = out_dir / "train_matrix.parquet"
    elif year == 2024:
        out_dir, run_dir = ROOT / ".val2024", ROOT / ".val2024_run"
        feature_dir = out_dir
        valid_path = run_dir / "features_2024.parquet"
        comp = np.load(
            ROOT / "reports" / "v21_hypothesis_validation" / "candidate_final_combo_2024.npz",
            allow_pickle=True,
        )
        row_id = comp["row_id"].astype(str)
        truth = pd.read_csv(run_dir / "truth.csv").set_index("row_id")
        y = truth.loc[row_id, P.TARGET].to_numpy("float64")
        row_meta = RB.load_row_meta(run_dir / "data")
        train_path = out_dir / "train_matrix.parquet"
    elif year == 2023:
        out_dir, run_dir = ROOT / ".val2023", ROOT / ".val2023_run"
        feature_dir = ROOT / "oof2023" / "final"
        valid_path = run_dir / "features_2023.parquet"
        comp = np.load(ROOT / "oof2023" / "components.npz", allow_pickle=True)
        row_id = comp["row_id"].astype(str)
        pooled = np.load(
            ROOT / "reports" / "v21_hypothesis_validation" / "pooled_fold_2023_Bstage.npz",
            allow_pickle=True,
        )
        y = pooled["y"].astype("float64")
        row_meta = RB.load_row_meta(ROOT / "oof2023" / "bundle" / "data")
        train_path = out_dir / "train_matrix.parquet"
    elif year == 2022:
        out_dir = ROOT / ".val2023"
        feature_dir = ROOT / "oof2023" / "final"
        valid_path = ROOT / "oof2022" / "features_2022.parquet"
        comp = np.load(ROOT / "oof2022" / "components.npz", allow_pickle=True)
        row_id = comp["row_id"].astype(str)
        truth = pd.read_csv(
            ROOT / "oof2022" / "oof_2022_holdout.csv.gz",
            usecols=["row_id", P.TARGET],
        )
        truth.index = truth["row_id"].astype(str)
        y = truth.loc[row_id, P.TARGET].to_numpy("float64")
        row_meta = RB.load_row_meta(ROOT / "oof2022" / "bundle" / "data")
        train_path = out_dir / "train_matrix.parquet"
    else:
        raise ValueError(year)

    artifacts_path = (
        ROOT / "oof2022" / "bundle" / "model" / "artifacts.json"
        if year == 2022 else out_dir / "artifacts.json"
    )
    art = json.loads(artifacts_path.read_text(encoding="utf-8"))
    art = json.loads(json.dumps(art))
    art["member_blend_by_game_type"] = drop_weights(art["member_blend_by_game_type"])

    parts = {
        k: comp[k].astype("float64")
        for k in comp.files
        if k not in ("row_id", "game_type", "final")
    }
    meta = pd.DataFrame(
        {"row_id": row_id, "game_type": comp["game_type"].astype(str)}
    ).set_index("row_id")
    meta = meta.join(row_meta[["batter_hand", "count_state"]])

    mfast_feats = json.loads((feature_dir / "mfast_feats.json").read_text(encoding="utf-8"))
    all_cols = json.loads((out_dir / "all_cols.json").read_text(encoding="utf-8"))
    hgb_feats = hgb_features(all_cols)
    union = list(dict.fromkeys(mfast_feats + hgb_feats))
    train_cols = list(dict.fromkeys(union + [P.TARGET, "season", "game_type"]))
    valid_cols = list(dict.fromkeys(union + ["row_id", "game_type"]))
    train = pq.read_table(train_path, columns=train_cols).to_pandas()
    if year == 2021:
        train = train[train["season"] <= 2020].reset_index(drop=True)
    elif year == 2022:
        train = train[train["season"] <= 2021].reset_index(drop=True)
    valid = pq.read_table(valid_path, columns=valid_cols).to_pandas()
    valid_row_id = valid["row_id"].astype(str).to_numpy()

    f_code = json.loads(artifacts_path.read_text(encoding="utf-8"))["str_maps"]["game_type"]["F"]
    age = year - 1 - train["season"].to_numpy("float64")
    half_life = np.where(train["game_type"].to_numpy() == f_code, F_HALFLIFE, HALFLIFE)
    weights = np.power(0.5, age / half_life).astype("float32")
    y_train = train[P.TARGET].to_numpy("float32")

    cat_idx = [mfast_feats.index(c) for c in P.CATS if c in mfast_feats]
    return {
        "year": year,
        "train": train,
        "valid": valid,
        "mfast_feats": mfast_feats,
        "hgb_feats": hgb_feats,
        "cat_idx": cat_idx,
        "weights": weights,
        "y_train": y_train,
        "y": y,
        "gt": meta["game_type"].to_numpy(),
        "valid_row_id": valid_row_id,
        "meta": meta,
        "parts": parts,
        "art": art,
    }


def cat_predict(d: dict, params: dict) -> np.ndarray:
    train_pool = Pool(
        d["train"][d["mfast_feats"]],
        d["y_train"],
        cat_features=d["cat_idx"],
        weight=d["weights"],
    )
    valid_pool = Pool(d["valid"][d["mfast_feats"]], cat_features=d["cat_idx"])
    model = CatBoostClassifier(**dict(params, random_seed=SEARCH_SEED))
    model.fit(train_pool)
    return model.predict_proba(valid_pool)[:, 1]


def aligned(d: dict, pred: np.ndarray) -> np.ndarray:
    out = pd.Series(pred, index=d["valid_row_id"]).reindex(d["meta"].index)
    if out.isna().any():
        raise RuntimeError(f"{d['year']} prediction alignment failed")
    return out.to_numpy("float64")


def prepare_control(d: dict) -> None:
    card = {c: int(d["train"][c].nunique()) for c in P.CATS if c in d["hgb_feats"]}
    cat_mask = [c in P.CATS and card.get(c, 999) <= 255 for c in d["hgb_feats"]]
    hgb = HistGradientBoostingClassifier(
        categorical_features=cat_mask,
        random_state=42,
        **V33_HGB,
    )
    hgb.fit(
        d["train"][d["hgb_feats"]],
        d["y_train"],
        sample_weight=d["weights"],
    )
    parts = dict(d["parts"])
    parts["hgb"] = aligned(d, hgb.predict_proba(d["valid"][d["hgb_feats"]])[:, 1])
    control_mfast = aligned(d, cat_predict(d, PROD_MFAST))
    parts["cat_mfast"] = control_mfast
    control_final = RB.recombine(parts, d["meta"], d["art"])
    mask_r = d["gt"] == "R"
    d["fixed_parts"] = parts
    d["control_mfast"] = control_mfast
    d["control_scores"] = {
        "all": bss(d["y"], control_final),
        "r": bss(d["y"][mask_r], control_final[mask_r]),
        "f": bss(d["y"][~mask_r], control_final[~mask_r]),
    }


def sample_params(trial: optuna.Trial) -> dict:
    return dict(
        FIXED_CAT,
        depth=trial.suggest_int("depth", 5, 6),
        iterations=trial.suggest_int("iterations", 100, 190),
        learning_rate=trial.suggest_float("learning_rate", 0.06, 0.13, log=True),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 20.0, 60.0, log=True),
        bagging_temperature=trial.suggest_float("bagging_temperature", 0.3, 0.8),
        random_strength=trial.suggest_float("random_strength", 0.3, 0.9),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sobol-trials", type=int, default=12)
    parser.add_argument("--tpe-trials", type=int, default=18)
    args = parser.parse_args()

    print("loading 3 walk-forward folds ...", flush=True)
    data = {year: load_fold(year) for year in YEARS}
    for year in YEARS:
        started = time.time()
        prepare_control(data[year])
        s = data[year]["control_scores"]
        print(
            f"[{year}] matched v33 control ALL={s['all']:+.2f} R={s['r']:+.2f} "
            f"F={s['f']:+.2f} [{time.time()-started:.0f}s]",
            flush=True,
        )

    report_dir = ROOT / "reports" / "v21_hypothesis_validation"
    jsonl_path = report_dir / "hpo_mfast_r_v33_trials.jsonl"
    db_path = report_dir / "hpo_mfast_r_v33.db"
    storage = f"sqlite:///{db_path.as_posix()}"
    study_name = "mfast_r_v33_walkforward"

    def objective(trial: optuna.Trial) -> float:
        started = time.time()
        params = sample_params(trial)
        deltas = {}
        for year in YEARS:
            d = data[year]
            candidate = aligned(d, cat_predict(d, params))
            r_mask = d["gt"] == "R"
            r_only = d["control_mfast"].copy()
            r_only[r_mask] = candidate[r_mask]
            parts = dict(d["fixed_parts"])
            parts["cat_mfast"] = r_only
            final = RB.recombine(parts, d["meta"], d["art"])
            deltas[year] = bss(d["y"][r_mask], final[r_mask]) - d["control_scores"]["r"]
        worst = float(min(deltas.values()))
        mean = float(np.mean(list(deltas.values())))
        rec = {
            "trial": trial.number,
            "params": {k: params[k] for k in (
                "depth", "iterations", "learning_rate", "l2_leaf_reg",
                "bagging_temperature", "random_strength",
            )},
            **{f"d_r_{year}": deltas[year] for year in YEARS},
            "worst_d_r": worst,
            "mean_d_r": mean,
            "elapsed_sec": round(time.time() - started, 1),
        }
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"[trial {trial.number}] worst={worst:+.3f} mean={mean:+.3f} "
            + " ".join(f"{y}={deltas[y]:+.3f}" for y in YEARS)
            + f" [{rec['elapsed_sec']:.0f}s]",
            flush=True,
        )
        trial.set_user_attr("mean_d_r", mean)
        for year, value in deltas.items():
            trial.set_user_attr(f"d_r_{year}", value)
        return worst

    qmc = optuna.samplers.QMCSampler(qmc_type="sobol", seed=20260817)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=qmc,
    )
    complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if complete == 0:
        study.enqueue_trial({
            "depth": 6,
            "iterations": 110,
            "learning_rate": 0.10,
            "l2_leaf_reg": 30.0,
            "bagging_temperature": 0.5,
            "random_strength": 0.5,
        })
    if complete < args.sobol_trials:
        study.optimize(objective, n_trials=args.sobol_trials - complete)

    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=optuna.samplers.TPESampler(seed=20260818, multivariate=True),
    )
    target = args.sobol_trials + args.tpe_trials
    complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if complete < target:
        study.optimize(objective, n_trials=target - complete)

    best = study.best_trial
    summary = {
        "objective": "max min(relative dR over 2022/2023/2024)",
        "best_trial": best.number,
        "best_value": best.value,
        "best_params": best.params,
        "best_user_attrs": best.user_attrs,
        "completed_trials": sum(
            t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
        ),
    }
    out = report_dir / "hpo_mfast_r_v33_best.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
