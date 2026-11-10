"""가장 단순화된 후보: hgb trial6를 R행에만 적용, cat_m105는 프로덕션 그대로(재학습조차 불요 --
캐시된 예측값 그대로 재사용). isotonic 피처도 없음. 2022 폴드(2019~2021만 학습, 하이퍼파라미터
탐색에 전혀 안 쓰인 진짜 제3의 연도)에서 검증. cat_m105를 안 건드리므로 GPU 재학습 없이
hgb만 학습하면 돼서 훨씬 빠름."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import recombine_blend as RB  # noqa: E402
import pipeline as P  # noqa: E402
import insfeat as INS  # noqa: E402

YEAR = 2022
HALFLIFE, F_HALFLIFE = 2.0, 1.0
DROP = ["cat_m065", "cat_m080"]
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
    print(f"[{YEAR}] baseline (cached, prod cat_m105 + prod hgb) ALL={base_all:+.2f} R={base_r:+.2f} F={base_f:+.2f}", flush=True)

    all_cols = json.loads((ROOT / ".val2023" / "all_cols.json").read_text(encoding="utf-8"))
    hgb_feats = lgbm_mode_feats(all_cols)
    needed_hgb = list(dict.fromkeys(hgb_feats + ["control_success", "season", "game_type"]))
    train_hgb_full = pq.read_table(ROOT / ".val2023" / "train_matrix.parquet", columns=needed_hgb).to_pandas()
    train_hgb = train_hgb_full[train_hgb_full["season"] <= (YEAR - 1)].reset_index(drop=True)
    valid_hgb = pq.read_table(ROOT / "oof2022" / "features_2022.parquet",
                               columns=[c for c in needed_hgb if c != "control_success"] + ["row_id"]).to_pandas()
    valid_row_id = valid_hgb["row_id"].astype(str).to_numpy()
    card = {c: int(train_hgb[c].nunique()) for c in P.CATS if c in hgb_feats}
    cat_mask_hgb = [c in P.CATS and card.get(c, 999) <= 255 for c in hgb_feats]
    is_f = train_hgb["game_type"].to_numpy() == art["str_maps"]["game_type"]["F"]
    age = ((YEAR - 1) - train_hgb["season"].to_numpy("float64"))
    w = np.power(0.5, age / np.where(is_f, F_HALFLIFE, HALFLIFE)).astype("float32")
    y_train = train_hgb["control_success"].to_numpy("float32")

    ts = time.time()
    hgb_model = HistGradientBoostingClassifier(categorical_features=cat_mask_hgb, random_state=42, **HGB_TRIAL6_PARAMS)
    hgb_model.fit(train_hgb[hgb_feats], y_train, sample_weight=w)
    new_hgb = hgb_model.predict_proba(valid_hgb[hgb_feats])[:, 1]
    print(f"[{YEAR}] hgb trial6 trained in {time.time()-ts:.0f}s", flush=True)

    hgb_series = pd.Series(new_hgb, index=valid_row_id).reindex(meta.index).to_numpy()
    is_r = gt == "R"

    for label, hgb_col in (("hgb_R_only", np.where(is_r, hgb_series, parts_base["hgb"])),
                            ("hgb_everywhere", hgb_series)):
        parts = dict(parts_base)
        parts["hgb"] = hgb_col
        final = RB.recombine(parts, meta, art2)
        a, r, f = bss(y_all, final), bss(y_all[gt == "R"], final[gt == "R"]), bss(y_all[gt == "F"], final[gt == "F"])
        print(f"[{YEAR}] {label}: ALL={a:+.2f} (d{a-base_all:+.2f}) R={r:+.2f} (d{r-base_r:+.2f}) "
              f"F={f:+.2f} (d{f-base_f:+.2f})", flush=True)

    print(f"[{YEAR}] total time {time.time()-t0:.0f}s", flush=True)
    print("[DONE]")


if __name__ == "__main__":
    main()
