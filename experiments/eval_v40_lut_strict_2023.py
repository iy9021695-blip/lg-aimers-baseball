"""Same as eval_v40_lut_strict_2024.py but for target_year=2023, using a
STRICT (2019-2022 only) leak-free LUT+FM, to cross-check whether the
parameter-optimum deviations found for 2024 are consistent across an
independent year before trusting them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import pickle

ROOT = Path(r"")
STRICT_DIR = ROOT / ".work" / "strict_lut_2023"
STRICT_DIR.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(ROOT / "code"))
import build_submission_v40_super_champion as B  # noqa: E402

B.TARGET_YEAR = 2023
B.ALL_SEASONS = [2019, 2020, 2021, 2022]  # 2023 excluded entirely


def build_strict_lut():
    print("Building STRICT (2019-2022 only) LUT+FM for 2023 holdout...", flush=True)
    meta = B.build_lut_and_fm(STRICT_DIR)
    print("done. levels:", [lv["name"] for lv in meta["levels"]], flush=True)
    return meta


def bss(y, p):
    return float(400_000.0 * (0.25 - np.mean((np.clip(p, 0, 1) - y) ** 2)))


def main():
    meta = build_strict_lut()
    lut_arrays = dict(np.load(STRICT_DIR / B.LUT_DATA_NAME, allow_pickle=False))
    fm_raw = dict(np.load(STRICT_DIR / B.FM_DATA_NAME, allow_pickle=False))
    p_keys = fm_raw["pitcher_keys"].astype(str)
    b_keys = fm_raw["batter_keys"].astype(str)
    p_map = {k: i for i, k in enumerate(p_keys)}
    b_map = {k: i for i, k in enumerate(b_keys)}
    p_emb, b_emb = fm_raw["pitcher_emb"], fm_raw["batter_emb"]

    R_W = dict(m105=0.23598592430888646, mfast=0.26367627368460167, mexp=0.15085075768486098, lgbm=0.01955873691490381, hgb=0.3299283074067471)
    F_W = dict(m105=0.16581710805447386, mfast=0.06524721680582361, mexp=0.3173994995560706, lgbm=0.269882653979619, hgb=0.18165352160401285)
    DEPTH7_W = {"R": 0.34, "F": 0.0}; HGB63_W = {"R": 0.10, "F": 0.0}
    RESID = {"cat_depth7": 0.65468636, "hgb63": 0.19531364}
    OFFSET = {"R": -0.01, "F": -0.0145}
    R_PLATT_T, R_PLATT_B = 0.9034, 0.00695
    mdir = ROOT / ".verify_code_script_2023" / "model"

    d = np.load(f"{ROOT}/reports/v21_hypothesis_validation/v40_blend_preds_2023.npz", allow_pickle=True)
    y = d["y"]; gt = d["gt"]; is_r = gt != "F"
    members = dict(m105=d["m105_logloss"], mfast=np.where(is_r, d["mfast_tuned"], d["mfast_prod"]),
                   mexp=d["mexp_logloss"], lgbm=d["lgbm"], hgb=d["hgb"])
    base_p = np.zeros_like(y)
    for k, mp in members.items():
        base_p += np.where(is_r, R_W[k], F_W[k]) * mp

    d7feats = json.load(open(f"{mdir}/depth7_feats.json")); d7m = CatBoostClassifier(); d7m.load_model(f"{mdir}/depth7_s19.cbm")
    h63feats = json.load(open(f"{mdir}/hgb63_feats.json")); h63m = pickle.load(open(f"{mdir}/hgb63.pkl", "rb"))
    vf = pd.read_parquet(f"{ROOT}/.val2023_run/features_2023.parquet")
    d7p = d7m.predict_proba(vf[d7feats])[:, 1]
    h63p = h63m.predict_proba(vf[h63feats])[:, 1]
    member_std = np.std(np.column_stack([*members.values(), d7p, h63p]), axis=1)
    hand = vf["batter_hand"].to_numpy()

    def true_full_base(bp):
        prob = bp.copy()
        hand2r = is_r & (hand.astype(str) == "2")
        if hand2r.any():
            direct = bp[hand2r].copy()
            direct += RESID["cat_depth7"] * (d7p[hand2r] - bp[hand2r])
            direct += RESID["hgb63"] * (h63p[hand2r] - bp[hand2r])
            prob[hand2r] = direct
        fb = ~hand2r
        dw = np.where(is_r, DEPTH7_W["R"], DEPTH7_W["F"]); hw = np.where(is_r, HGB63_W["R"], HGB63_W["F"])
        prob[fb] = (1 - dw[fb]) * bp[fb] + dw[fb] * d7p[fb]
        prob[fb] = (1 - hw[fb]) * prob[fb] + hw[fb] * h63p[fb]
        return prob

    full_base = true_full_base(base_p)
    off = np.where(is_r, OFFSET["R"], OFFSET["F"])
    full_base = np.clip(full_base + off, 1e-6, 1 - 1e-6)

    def logit(p, eps=1e-6):
        p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))

    def apply_platt(p, T, b):
        p = p.copy(); lg = logit(p[is_r]); p[is_r] = sigmoid((lg + b) / T)
        return np.clip(p, 1e-6, 1 - 1e-6)

    rows = pd.DataFrame({
        "game_type": gt.astype(str), "game_month": vf["game_month"].to_numpy(),
        "pitcher_hand": vf["pitcher_hand"].to_numpy(), "batter_hand": vf["batter_hand"].to_numpy(),
        "balls_before": vf["balls_before"].to_numpy(), "strikes_before": vf["strikes_before"].to_numpy(),
        "inning": vf["inning"].to_numpy(), "num_runners_on": vf["num_runners_on"].to_numpy(),
        "li": vf["li"].to_numpy(), "pitcher_id": vf["pitcher_id"].to_numpy(),
        "batter_team_id": vf["batter_team_id"].to_numpy(), "batter_id": vf["batter_id"].to_numpy(),
    })
    rows["inning_bucket"] = pd.cut(rows["inning"], [-np.inf, 3, 6, 9, np.inf], labels=False).fillna(-1).astype("int8")
    rows["li_band"] = pd.cut(rows["li"], [-np.inf, 0.5, 1.0, 2.0, np.inf], labels=False).fillna(-1).astype("int8")
    p_target = vf["pitcher_id"].astype(str).to_numpy(); b_target = vf["batter_id"].astype(str).to_numpy()
    p_idx = np.array([p_map.get(k, -1) for k in p_target], dtype="int32")
    b_idx = np.array([b_map.get(k, -1) for k in b_target], dtype="int32")

    def apply_lut_fm(p_base, alpha_scale, gain_r, gain_f, clip_r, clip_f, late_inn_boost, w_logit, g_fm, c_fm):
        posterior = np.zeros(len(rows), dtype="float64")
        rr = rows.copy(); rr["__order"] = np.arange(len(rr))
        for i, level in enumerate(meta["levels"]):
            keys = level["keys"]
            tab = pd.DataFrame({c: lut_arrays[f"L{i}__{c}"] for c in keys})
            tab["sum_weight"] = lut_arrays[f"L{i}__sum_weight"]; tab["sum_target"] = lut_arrays[f"L{i}__sum_target"]
            joined = rr[keys + ["__order"]].merge(tab, on=keys, how="left", sort=False).sort_values("__order")
            sw = joined["sum_weight"].fillna(0.0).to_numpy("float64")
            raw = np.divide(joined["sum_target"].fillna(0.0).to_numpy("float64"), sw,
                             out=np.zeros(len(rr), dtype="float64"), where=sw > 0)
            alpha = float(level["alpha"]) * alpha_scale
            trust = sw / (sw + alpha)
            posterior = trust * raw + (1.0 - trust) * posterior
        inn_bucket = rows["inning_bucket"].to_numpy()
        boost = np.where(inn_bucket >= 2, late_inn_boost, 0.0)
        delta_r = np.clip(posterior, -clip_r, clip_r) * (gain_r * (1.0 + boost))
        delta_f = np.clip(posterior, -clip_f, clip_f) * (gain_f * (1.0 + boost))
        delta = np.where(is_r, delta_r, delta_f)
        p_prob = np.clip(p_base + delta, 1e-6, 1 - 1e-6)
        if w_logit > 0:
            p_logit_ = sigmoid(logit(p_base) + delta * 4.0)
            p_lut = (1.0 - w_logit) * p_prob + w_logit * p_logit_
        else:
            p_lut = p_prob
        valid_mask = (p_idx >= 0) & (b_idx >= 0)
        fm_dot = np.zeros(len(rows), dtype="float64")
        if np.any(valid_mask):
            fm_dot[valid_mask] = np.sum(p_emb[p_idx[valid_mask]] * b_emb[b_idx[valid_mask]], axis=1)
        delta_fm = np.clip(fm_dot, -c_fm, c_fm) * g_fm
        return np.clip(p_lut + delta_fm, 1e-6, 1 - 1e-6)

    DEFAULTS = dict(alpha_scale=10.0, gain_r=0.70, gain_f=0.30, clip_r=0.05, clip_f=0.05,
                     late_inn_boost=0.20, w_logit=0.30, g_fm=0.04, c_fm=0.025)

    def eval_cfg(T, b, **over):
        cfg = dict(DEFAULTS); cfg.update(over)
        p = apply_platt(full_base, T, b)
        p = apply_lut_fm(p, **cfg)
        return bss(y[is_r], p[is_r]), bss(y, p)

    base_r, base_all = eval_cfg(R_PLATT_T, R_PLATT_B)
    # Exact T=.95 + R-only TabM + predeclared count-patch evaluation.
    p_t95 = apply_lut_fm(apply_platt(full_base, 0.95, R_PLATT_B), **DEFAULTS)
    tab = np.load(ROOT / "../LG_BASEBALL/tabm_oof/tabm_oof_2023.npz")
    strict_ids = np.load(ROOT / "reports/v21_hypothesis_validation/v40_STRICT_blend_preds_2023.npz")["row_id"].astype(str)
    tab_df = pd.DataFrame({"row_id": tab["row_id"].astype(str), "tabm": tab["tabm_p"].astype(float)})
    tabm = pd.DataFrame({"row_id": strict_ids}).merge(tab_df, on="row_id", validate="one_to_one")["tabm"].to_numpy()
    p_t95_tabm = p_t95.copy(); p_t95_tabm[is_r] = .8*p_t95[is_r] + .2*tabm[is_r]
    # Freeze dynamic-Platt thresholds on 2023; 2024 consumes the same numbers.
    abs_logit = np.abs(logit(full_base))
    dyn_thr = {"member_std_q75": float(np.quantile(member_std[is_r], .75)),
               "abs_logit_q75": float(np.quantile(abs_logit[is_r], .75))}
    (ROOT / "../LG_BASEBALL/tabm_oof/dynamic_rplatt_thresholds_2023.json").write_text(
        json.dumps(dyn_thr, indent=2), encoding="utf-8")
    def eval_dynamic(name, t_arr, b_arr):
        pp=full_base.copy(); pp[is_r]=sigmoid((logit(pp[is_r])+b_arr[is_r])/t_arr[is_r])
        q=apply_lut_fm(pp, **DEFAULTS); q[is_r]=.8*q[is_r]+.2*tabm[is_r]
        return {"year":2023,"name":name,"delta":bss(y,q)-bss(y,p_t95_tabm)}
    dyn_rows=[]; base_t=np.full(len(y),.95); base_b=np.full(len(y),R_PLATT_B)
    masks={"disagree":is_r&(member_std>=dyn_thr["member_std_q75"]),
           "confidence":is_r&(abs_logit>=dyn_thr["abs_logit_q75"]),
           "low_n":is_r&(vf["asof_pitcher_n"].to_numpy()<=2000)}
    for key,mask in masks.items():
        for th in (.98,1.0,1.03):
            tt=base_t.copy();tt[mask]=th;dyn_rows.append(eval_dynamic(f"{key}_T{th}",tt,base_b))
    for db in (.005,.01,.02,.03):
        bb=base_b.copy();mask=is_r&(rows["balls_before"].to_numpy()==0)&(rows["strikes_before"].to_numpy()==1);bb[mask]+=db
        dyn_rows.append(eval_dynamic(f"count01_db{db}",base_t,bb))
        tt=base_t.copy();tt[masks["disagree"]]=1.0;dyn_rows.append(eval_dynamic(f"disagree_T1_count01_db{db}",tt,bb))
    pd.DataFrame(dyn_rows).to_csv(ROOT / "../LG_BASEBALL/tabm_oof/dynamic_rplatt_2023.csv",index=False)
    print("\nDynamic R-Platt:\n",pd.DataFrame(dyn_rows).sort_values("delta",ascending=False).to_string(index=False),flush=True)
    # Label-derived calibration slopes are fitted on 2023 dev and frozen for 2024.
    from sklearn.linear_model import LogisticRegression
    tab_gap=np.abs(tabm-p_t95)
    slope_thr={"member_std":dyn_thr["member_std_q75"],"abs_logit":dyn_thr["abs_logit_q75"],
               "tabm_gap":float(np.quantile(tab_gap[is_r],.75))}
    conditions={"member_std":member_std>=slope_thr["member_std"],
                "abs_logit":abs_logit>=slope_thr["abs_logit"],
                "tabm_gap":tab_gap>=slope_thr["tabm_gap"],
                "low_n":vf["asof_pitcher_n"].to_numpy()<=2000,
                "tabm_up":tabm>=p_t95}
    def fitted_t(mask):
        z=logit(full_base)[mask].reshape(-1,1); yy=y[mask]
        lr=LogisticRegression(C=1e4,solver="lbfgs",max_iter=1000).fit(z,yy)
        return float(np.clip(1.0/max(float(lr.coef_[0,0]),.05),.70,1.20))
    rules={"thresholds":slope_thr,"groups":{}}
    slope_rows=[]
    for name,cond in conditions.items():
        hi=is_r&cond;lo=is_r&~cond;thi=fitted_t(hi);tlo=fitted_t(lo)
        rules["groups"][name]={"t_hi":thi,"t_lo":tlo,"n_hi":int(hi.sum()),"n_lo":int(lo.sum())}
        for shrink in (.25,.5,1.):
            tt=base_t.copy();tt[hi]=.95+shrink*(thi-.95);tt[lo]=.95+shrink*(tlo-.95)
            rec=eval_dynamic(f"slope_{name}_shrink{shrink}",tt,base_b);rec.update(t_hi=tt[hi][0],t_lo=tt[lo][0]);slope_rows.append(rec)
    (ROOT / "../LG_BASEBALL/tabm_oof/calibration_slope_rules_2023.json").write_text(json.dumps(rules,indent=2),encoding="utf-8")
    pd.DataFrame(slope_rows).to_csv(ROOT / "../LG_BASEBALL/tabm_oof/calibration_slope_dynamic_2023.csv",index=False)
    print("\nCalibration-slope dynamic T:\n",pd.DataFrame(slope_rows).sort_values("delta",ascending=False).to_string(index=False),flush=True)
    # Correct logistic calibration composition: slope determines T and the
    # fitted intercept must simultaneously determine b.
    def fitted_tb(mask):
        z=logit(full_base)[mask].reshape(-1,1);yy=y[mask]
        lr=LogisticRegression(C=1e4,solver="lbfgs",max_iter=1000).fit(z,yy);s=max(float(lr.coef_[0,0]),.05)
        return float(np.clip(1/s,.70,1.20)),float(np.clip(float(lr.intercept_[0])/s,-.10,.10))
    tb_rules={"thresholds":slope_thr,"groups":{}};tb_rows=[]
    for name,cond in conditions.items():
        hi=is_r&cond;lo=is_r&~cond;thi,bhi=fitted_tb(hi);tlo,blo=fitted_tb(lo)
        tb_rules["groups"][name]={"t_hi":thi,"b_hi":bhi,"t_lo":tlo,"b_lo":blo,"n_hi":int(hi.sum()),"n_lo":int(lo.sum())}
        for shrink in (.25,.5,1.):
            tt=base_t.copy();bb=base_b.copy();tt[hi]=.95+shrink*(thi-.95);tt[lo]=.95+shrink*(tlo-.95);bb[hi]=R_PLATT_B+shrink*(bhi-R_PLATT_B);bb[lo]=R_PLATT_B+shrink*(blo-R_PLATT_B)
            rec=eval_dynamic(f"slope_intercept_{name}_shrink{shrink}",tt,bb);rec.update(t_hi=tt[hi][0],t_lo=tt[lo][0],b_hi=bb[hi][0],b_lo=bb[lo][0]);tb_rows.append(rec)
    (ROOT / "../LG_BASEBALL/tabm_oof/calibration_slope_intercept_rules_2023.json").write_text(json.dumps(tb_rules,indent=2),encoding="utf-8")
    pd.DataFrame(tb_rows).to_csv(ROOT / "../LG_BASEBALL/tabm_oof/calibration_slope_intercept_2023.csv",index=False)
    print("\nCalibration slope+intercept:\n",pd.DataFrame(tb_rows).sort_values("delta",ascending=False).to_string(index=False),flush=True)
    np.savez_compressed(
        ROOT / "../LG_BASEBALL/tabm_oof/t095_exact_base_2023.npz",
        row_id=strict_ids, y=y, is_r=is_r, p_t95=p_t95,
        p_t95_tabm=p_t95_tabm, tabm=tabm,
    )
    patches = {"01": {(0,1):.007}, "12": {(1,2):.005}, "22": {(2,2):.003},
               "combined": {(0,1):.007,(1,2):.005,(2,2):.003}}
    patch_rows=[]
    for name, spec in patches.items():
        q=p_t95_tabm.copy()
        for (bb,ss),dd in spec.items():
            q[is_r & (rows["balls_before"].to_numpy()==bb) & (rows["strikes_before"].to_numpy()==ss)] += dd
        patch_rows.append({"year":2023,"patch":name,"delta":bss(y,q)-bss(y,p_t95_tabm)})
    pd.DataFrame(patch_rows).to_csv(ROOT / "../LG_BASEBALL/tabm_oof/t095_count_patch_2023.csv",index=False)
    print("\nT=.95 + TabM count patches:\n",pd.DataFrame(patch_rows).to_string(index=False),flush=True)
    no_lut_r, no_lut_all = bss(y[is_r], full_base[is_r]), bss(y, full_base)
    print(f"\nno-LUT-no-Platt baseline: R={no_lut_r:+.2f} ALL={no_lut_all:+.2f}")
    print(f"current v40 params (STRICT 2023 LUT): R={base_r:+.2f}({base_r-no_lut_r:+.2f}) ALL={base_all:+.2f}({base_all-no_lut_all:+.2f})")

    print("\n--- R-Platt T ---")
    for T in (0.7, 0.8, 0.85, 0.9034, 0.95, 1.0, 1.1):
        r, a = eval_cfg(T, R_PLATT_B)
        print(f"  T={T:.4f}: R={r:+.2f}({r-base_r:+.2f}) ALL={a:+.2f}({a-base_all:+.2f})" + (" <-cur" if abs(T-R_PLATT_T)<1e-6 else ""))

    print("\n--- R-Platt b ---")
    for b in (-0.02, -0.01, 0.0, 0.00695, 0.01, 0.02, 0.03):
        r, a = eval_cfg(R_PLATT_T, b)
        print(f"  b={b:+.5f}: R={r:+.2f}({r-base_r:+.2f}) ALL={a:+.2f}({a-base_all:+.2f})" + (" <-cur" if abs(b-R_PLATT_B)<1e-6 else ""))

    for axis, values in [("alpha_scale", [3, 5, 7, 10, 15, 20]), ("gain_r", [0.0, 0.3, 0.5, 0.7, 0.85, 1.0]),
                          ("gain_f", [0.0, 0.15, 0.3, 0.45, 0.6]), ("clip_r", [0.02, 0.035, 0.05, 0.07, 0.10]),
                          ("late_inn_boost", [0.0, 0.1, 0.2, 0.3, 0.4]), ("w_logit", [0.0, 0.15, 0.3, 0.45, 0.6]),
                          ("g_fm", [0.0, 0.02, 0.04, 0.06, 0.08]), ("c_fm", [0.01, 0.0175, 0.025, 0.035, 0.05])]:
        print(f"\n--- {axis} (cur={DEFAULTS[axis]}) ---")
        for v in values:
            r, a = eval_cfg(R_PLATT_T, R_PLATT_B, **{axis: v})
            mark = " <-cur" if abs(v - DEFAULTS[axis]) < 1e-9 else ""
            print(f"  {axis}={v}: R={r:+.2f}({r-base_r:+.2f}) ALL={a:+.2f}({a-base_all:+.2f}){mark}")


if __name__ == "__main__":
    main()
