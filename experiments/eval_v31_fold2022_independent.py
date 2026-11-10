"""v31 후보(cat_m105 trial12+reverse-isotonic, hgb R전용 trial6)를 2022 폴드(2019~2021만
학습 -> 2022 예측)에서 독립적으로 재검증. 이 연도는 하이퍼파라미터 탐색에 전혀 쓰이지
않았던 진짜 제3의 연도 -- Platt이 신뢰받았던 것과 같은 방식(재피팅 없이 다른 연도에도
통하는지). season<=2021로 필터링한 .val2023/train_matrix.parquet(2019~2022분, 138컬럼
전체 피처 확인됨) 재사용, 새로 안 만듦."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import recombine_blend as RB  # noqa: E402
import pipeline as P  # noqa: E402
import insfeat as INS  # noqa: E402

SEEDS = (42, 1, 7, 13)
HALFLIFE, F_HALFLIFE = 2.0, 1.0
YEAR = 2022
DROP = ["cat_m065", "cat_m080"]
BASE_CATS = ["game_dayofweek", "top_bottom", "game_type", "base_state", "pitcher_id",
             "batter_id", "pitcher_hand", "batter_hand", "pitcher_team_id",
             "batter_team_id", "count_state", "hand_matchup", "pitcher_experience_bucket"]
REVERSE_COLS = ["p_ins_reverse", "asof_pitcher_reverse_rate"]

M105_PROD_PARAMS = dict(iterations=150, depth=6, learning_rate=0.06, l2_leaf_reg=30,
                         bootstrap_type="Bayesian", bagging_temperature=0.5, random_strength=0.5,
                         boost_from_average=False, leaf_estimation_iterations=10, max_ctr_complexity=1,
                         one_hot_max_size=2, loss_function="Logloss", eval_metric="BrierScore",
                         verbose=0, task_type="GPU", devices="0")
M105_TRIAL12_PARAMS = dict(M105_PROD_PARAMS, depth=5, l2_leaf_reg=34.938003146511726,
                            learning_rate=0.1224869576187969, iterations=173,
                            bagging_temperature=0.32233608176127823, random_strength=0.6273897655209495)
HGB_PROD_PARAMS = dict(learning_rate=0.12, max_iter=80, max_leaf_nodes=31,
                        min_samples_leaf=500, l2_regularization=20.0, max_bins=255, early_stopping=False)
HGB_TRIAL6_PARAMS = dict(learning_rate=0.18293517328594538, max_iter=72, max_leaf_nodes=73,
                          min_samples_leaf=589, l2_regularization=1.2385137298860929,
                          max_bins=255, early_stopping=False)


def bss(y, p):
    return float(400_000.0 * (0.25 - np.mean((np.clip(p, 0, 1) - y) ** 2)))


def drop_weights(member_by_type):
    out = {}
    for gtp, w in member_by_type.items():
        w2 = {k: v for k, v in w.items() if k not in DROP}
        tot = sum(w2.values())
        out[gtp] = {k: v / tot for k, v in w2.items()}
    return out


def lgbm_mode_feats(cols):
    base = [c for c in cols if c not in P.ERA_FEATS and c not in P.SHRUNK_FEATS
            and c not in INS.FEATS and c not in INS.EXP_FEATS]
    return base + P.ERA_FEATS + P.SHRUNK_FEATS


def add_isotonic_feats(train, valid, y_train):
    train = train.copy(); valid = valid.copy()
    new_feats = []
    for col in REVERSE_COLS:
        x = train[col].to_numpy("float64")
        ok = ~np.isnan(x)
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
        iso.fit(x[ok], y_train[ok])
        new_col = f"{col}_iso"
        tr_x = train[col].to_numpy("float64"); va_x = valid[col].to_numpy("float64")
        tr_out = np.full(len(train), np.nan, dtype="float32"); va_out = np.full(len(valid), np.nan, dtype="float32")
        tr_ok = ~np.isnan(tr_x); va_ok = ~np.isnan(va_x)
        tr_out[tr_ok] = iso.predict(tr_x[tr_ok]).astype("float32")
        va_out[va_ok] = iso.predict(va_x[va_ok]).astype("float32")
        train[new_col] = tr_out; valid[new_col] = va_out
        new_feats.append(new_col)
    return train, valid, new_feats


def main() -> None:
    t0 = time.time()
    art = json.loads((ROOT / "oof2022" / "bundle" / "model" / "artifacts.json").read_text(encoding="utf-8"))
    comp = np.load(ROOT / "oof2022" / "components.npz", allow_pickle=True)
    row_id_all = comp["row_id"].astype(str)
    holdout = pd.read_csv(ROOT / "oof2022" / "oof_2022_holdout.csv.gz", usecols=["row_id", "control_success", "game_type"])
    holdout = holdout.set_index(holdout["row_id"].astype(str))
    y_all = holdout.loc[row_id_all, "control_success"].to_numpy("float64")
    meta = pd.DataFrame({"row_id": row_id_all, "game_type": comp["game_type"].astype(str)}).set_index("row_id")
    raw_meta = RB.load_row_meta(ROOT / "oof2022" / "bundle" / "data")
    meta = meta.join(raw_meta[["batter_hand", "count_state"]])
    parts_base = {k: comp[k].astype("float64") for k in comp.files if k not in ("row_id", "game_type", "final")}

    art2 = json.loads(json.dumps(art)); art2["member_blend_by_game_type"] = drop_weights(art["member_blend_by_game_type"])
    baseline_B = RB.recombine(parts_base, meta, art2)
    gt = meta["game_type"].to_numpy()
    base_all, base_r, base_f = bss(y_all, baseline_B), bss(y_all[gt == "R"], baseline_B[gt == "R"]), bss(y_all[gt == "F"], baseline_B[gt == "F"])
    print(f"[{YEAR}] baseline (cached oof2022 components) ALL={base_all:+.2f} R={base_r:+.2f} F={base_f:+.2f}", flush=True)

    m105_feats = json.loads((ROOT / ".submission_v31a" / "model" / "m105_feats.json").read_text(encoding="utf-8"))
    m105_feats_base = [c for c in m105_feats if c not in ("p_ins_reverse_iso", "asof_pitcher_reverse_rate_iso")]

    needed_m105 = list(dict.fromkeys(m105_feats_base + ["control_success", "season", "game_type"]))
    train_full = pq.read_table(ROOT / ".val2023" / "train_matrix.parquet", columns=needed_m105).to_pandas()
    train_m105 = train_full[train_full["season"] <= (YEAR - 1)].reset_index(drop=True)
    print(f"[{YEAR}] train rows (season<={YEAR-1}): {len(train_m105):,}, season range "
          f"{train_m105['season'].min()}-{train_m105['season'].max()}", flush=True)
    valid_m105 = pq.read_table(ROOT / "oof2022" / "features_2022.parquet",
                                columns=[c for c in needed_m105 if c != "control_success"] + ["row_id"]).to_pandas()
    valid_row_id = valid_m105["row_id"].astype(str).to_numpy()

    y_train = train_m105["control_success"].to_numpy("float32")
    is_f_train = train_m105["game_type"].to_numpy() == art["str_maps"]["game_type"]["F"]
    age = ((YEAR - 1) - train_m105["season"].to_numpy("float64"))
    halflife_arr = np.where(is_f_train, F_HALFLIFE, HALFLIFE)
    w_all = np.power(0.5, age / halflife_arr).astype("float32")

    train_m105_iso, valid_m105_iso, iso_feats = add_isotonic_feats(train_m105, valid_m105, y_train.astype("float64"))
    m105_feats_combined = m105_feats_base + iso_feats
    cat_idx_control = [m105_feats_base.index(c) for c in BASE_CATS if c in m105_feats_base]
    cat_idx_combined = [m105_feats_combined.index(c) for c in BASE_CATS if c in m105_feats_combined]

    # -------- hgb data (lgbm-mode feats), same season filter --------
    all_cols = json.loads((ROOT / ".val2023" / "all_cols.json").read_text(encoding="utf-8"))
    hgb_feats = lgbm_mode_feats(all_cols)
    needed_hgb = list(dict.fromkeys(hgb_feats + ["control_success", "season", "game_type"]))
    train_hgb_full = pq.read_table(ROOT / ".val2023" / "train_matrix.parquet", columns=needed_hgb).to_pandas()
    train_hgb = train_hgb_full[train_hgb_full["season"] <= (YEAR - 1)].reset_index(drop=True)
    valid_hgb = pq.read_table(ROOT / "oof2022" / "features_2022.parquet",
                               columns=[c for c in needed_hgb if c != "control_success"] + ["row_id"]).to_pandas()
    card = {c: int(train_hgb[c].nunique()) for c in P.CATS if c in hgb_feats}
    cat_mask_hgb = [c in P.CATS and card.get(c, 999) <= 255 for c in hgb_feats]
    is_f_h = train_hgb["game_type"].to_numpy() == art["str_maps"]["game_type"]["F"]
    age_h = ((YEAR - 1) - train_hgb["season"].to_numpy("float64"))
    w_h = np.power(0.5, age_h / np.where(is_f_h, F_HALFLIFE, HALFLIFE)).astype("float32")
    y_h = train_hgb["control_success"].to_numpy("float32")

    results = {}
    for variant in ("control", "v31_candidate"):
        ts = time.time()
        tr, va, ft, ci, params = ((train_m105, valid_m105, m105_feats_base, cat_idx_control, M105_PROD_PARAMS)
                                   if variant == "control" else
                                   (train_m105_iso, valid_m105_iso, m105_feats_combined, cat_idx_combined, M105_TRIAL12_PARAMS))
        acc = np.zeros(len(va), dtype="float64")
        for seed in SEEDS:
            m = CatBoostClassifier(**dict(params, random_seed=seed))
            m.fit(Pool(tr[ft], y_train, cat_features=ci, weight=w_all))
            acc += m.predict_proba(Pool(va[ft], cat_features=ci))[:, 1]
        new_cat_m105 = acc / len(SEEDS)
        print(f"[{YEAR}] {variant} cat_m105 (4seed) done in {time.time()-ts:.0f}s", flush=True)

        ts = time.time()
        hgb_params = HGB_PROD_PARAMS if variant == "control" else HGB_TRIAL6_PARAMS
        hgb_model = HistGradientBoostingClassifier(categorical_features=cat_mask_hgb, random_state=42, **hgb_params)
        hgb_model.fit(train_hgb[hgb_feats], y_h, sample_weight=w_h)
        new_hgb = hgb_model.predict_proba(valid_hgb[hgb_feats])[:, 1]
        print(f"[{YEAR}] {variant} hgb done in {time.time()-ts:.0f}s", flush=True)

        parts = dict(parts_base)
        parts["cat_m105"] = pd.Series(new_cat_m105, index=valid_row_id).reindex(meta.index).to_numpy()
        if variant == "v31_candidate":
            hgb_series = pd.Series(new_hgb, index=valid_row_id).reindex(meta.index).to_numpy()
            is_r = gt == "R"
            parts["hgb"] = np.where(is_r, hgb_series, parts_base["hgb"])
        else:
            parts["hgb"] = pd.Series(new_hgb, index=valid_row_id).reindex(meta.index).to_numpy()

        final = RB.recombine(parts, meta, art2)
        a, r, f = bss(y_all, final), bss(y_all[gt == "R"], final[gt == "R"]), bss(y_all[gt == "F"], final[gt == "F"])
        print(f"[{YEAR}] {variant} ALL={a:+.2f} (d{a-base_all:+.2f}) R={r:+.2f} (d{r-base_r:+.2f}) "
              f"F={f:+.2f} (d{f-base_f:+.2f})", flush=True)
        results[variant] = {"all": a, "r": r, "f": f, "d_all": a - base_all, "d_r": r - base_r, "d_f": f - base_f}

    rel_r = results["v31_candidate"]["r"] - results["control"]["r"]
    rel_all = results["v31_candidate"]["all"] - results["control"]["all"]
    print(f"\n[{YEAR}] v31_candidate vs control (independent 3rd-year check): "
          f"d_R(relative)={rel_r:+.2f} d_ALL(relative)={rel_all:+.2f}", flush=True)
    print(f"[{YEAR}] total time {time.time()-t0:.0f}s", flush=True)

    out = {"baseline": {"all": base_all, "r": base_r, "f": base_f}, "variants": results,
           "relative": {"d_r": rel_r, "d_all": rel_all}}
    (ROOT / "reports" / "v21_hypothesis_validation" / "v31_fold2022_independent.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE]")


if __name__ == "__main__":
    main()
