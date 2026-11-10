"""No-retraining precision audit of every post-blend scalar in v40's real
formula: R-Platt (T, b), LUT (alpha_scale, gain_r, gain_f, clip_r, clip_f,
late_inn_boost, w_logit), and FM (g_fm, c_fm). All of these apply to an
ALREADY-COMPUTED blend probability plus precomputed static artifacts
(residual_lut_v40.npz/.json, residual_fm_v40.npz) -- so every value can be
swept using cached member predictions, no retraining needed. One axis at a
time, current v40 value held fixed for the rest, real R/F/ALL BSS via the
true full blend formula (depth7 + hgb63 + batter_hand residual + offset +
Platt + LUT + FM), for 2023 and 2024.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

ROOT = r""
MODEL_DIR = f"{ROOT}/.submission_v40_super_champion/model"
YEARS = (2023, 2024)
MODEL_DIRS = {2023: f"{ROOT}/oof2023/final", 2024: f"{ROOT}/.val2024"}

R_W = dict(m105=0.23598592430888646, mfast=0.26367627368460167,
           mexp=0.15085075768486098, lgbm=0.01955873691490381, hgb=0.3299283074067471)
F_W = dict(m105=0.16581710805447386, mfast=0.06524721680582361,
           mexp=0.3173994995560706, lgbm=0.269882653979619, hgb=0.18165352160401285)
DEPTH7_W = {"R": 0.34, "F": 0.0}
HGB63_W = {"R": 0.10, "F": 0.0}
RESID = {"cat_depth7": 0.65468636, "hgb63": 0.19531364}
OFFSET = {"R": -0.01, "F": -0.0145}

R_PLATT_T, R_PLATT_B = 0.9034, 0.00695


def bss(y, p):
    return float(400_000.0 * (0.25 - np.mean((np.clip(p, 0, 1) - y) ** 2)))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def true_full_base(base_p, d7, h63, is_r, hand):
    prob = base_p.copy()
    hand2r = is_r & (hand.astype(str) == "2")
    if hand2r.any():
        direct = base_p[hand2r].copy()
        direct += RESID["cat_depth7"] * (d7[hand2r] - base_p[hand2r])
        direct += RESID["hgb63"] * (h63[hand2r] - base_p[hand2r])
        prob[hand2r] = direct
    fb = ~hand2r
    dw = np.where(is_r, DEPTH7_W["R"], DEPTH7_W["F"])
    hw = np.where(is_r, HGB63_W["R"], HGB63_W["F"])
    prob[fb] = (1 - dw[fb]) * base_p[fb] + dw[fb] * d7[fb]
    prob[fb] = (1 - hw[fb]) * prob[fb] + hw[fb] * h63[fb]
    return prob


def apply_offset(p, is_r):
    off = np.where(is_r, OFFSET["R"], OFFSET["F"])
    return np.clip(p + off, 1e-6, 1 - 1e-6)


def apply_platt(p, is_r, T, b):
    p = p.copy()
    lg = logit(p[is_r])
    p[is_r] = sigmoid((lg + b) / T)
    return np.clip(p, 1e-6, 1 - 1e-6)


def apply_lut_fm(p_base, rows, is_r, lut_meta, lut_arrays, fm_arrays,
                  alpha_scale, gain_r, gain_f, clip_r, clip_f, late_inn_boost, w_logit,
                  g_fm, c_fm):
    posterior = np.zeros(len(rows), dtype="float64")
    rows = rows.copy()
    rows["__order"] = np.arange(len(rows))
    for i, level in enumerate(lut_meta["levels"]):
        keys = level["keys"]
        tab = pd.DataFrame({c: lut_arrays[f"L{i}__{c}"] for c in keys})
        tab["sum_weight"] = lut_arrays[f"L{i}__sum_weight"]
        tab["sum_target"] = lut_arrays[f"L{i}__sum_target"]
        joined = rows[keys + ["__order"]].merge(tab, on=keys, how="left", sort=False)
        joined = joined.sort_values("__order")
        sw = joined["sum_weight"].fillna(0.0).to_numpy("float64")
        raw = np.divide(joined["sum_target"].fillna(0.0).to_numpy("float64"), sw,
                         out=np.zeros(len(rows), dtype="float64"), where=sw > 0)
        alpha = float(level["alpha"]) * alpha_scale
        trust = sw / (sw + alpha)
        posterior = trust * raw + (1.0 - trust) * posterior

    inn_bucket = rows["inning_bucket"].to_numpy()
    boost = np.where(inn_bucket >= 2, late_inn_boost, 0.0)
    eff_gain_r = gain_r * (1.0 + boost)
    eff_gain_f = gain_f * (1.0 + boost)
    delta_r = np.clip(posterior, -clip_r, clip_r) * eff_gain_r
    delta_f = np.clip(posterior, -clip_f, clip_f) * eff_gain_f
    delta = np.where(is_r, delta_r, delta_f)

    p_prob = np.clip(p_base + delta, 1e-6, 1 - 1e-6)
    if w_logit > 0:
        base_logit = logit(p_base)
        p_logit_ = sigmoid(base_logit + delta * 4.0)
        p_lut = (1.0 - w_logit) * p_prob + w_logit * p_logit_
    else:
        p_lut = p_prob

    p_idx, b_idx, p_emb, b_emb = fm_arrays
    valid_mask = (p_idx >= 0) & (b_idx >= 0)
    fm_dot = np.zeros(len(rows), dtype="float64")
    if np.any(valid_mask):
        fm_dot[valid_mask] = np.sum(p_emb[p_idx[valid_mask]] * b_emb[b_idx[valid_mask]], axis=1)
    delta_fm = np.clip(fm_dot, -c_fm, c_fm) * g_fm
    return np.clip(p_lut + delta_fm, 1e-6, 1 - 1e-6)


def main() -> None:
    lut_meta = json.load(open(f"{MODEL_DIR}/residual_lut_v40.json", encoding="utf-8"))
    lut_arrays = dict(np.load(f"{MODEL_DIR}/residual_lut_v40.npz", allow_pickle=False))
    fm_raw = dict(np.load(f"{MODEL_DIR}/residual_fm_v40.npz", allow_pickle=False))
    p_keys = fm_raw["pitcher_keys"].astype(str)
    b_keys = fm_raw["batter_keys"].astype(str)
    p_map = {k: i for i, k in enumerate(p_keys)}
    b_map = {k: i for i, k in enumerate(b_keys)}
    p_emb, b_emb = fm_raw["pitcher_emb"], fm_raw["batter_emb"]

    DEFAULTS = dict(alpha_scale=float(lut_meta["alpha_scale"]), gain_r=float(lut_meta["gain_r"]),
                     gain_f=float(lut_meta["gain_f"]), clip_r=float(lut_meta["clip_r"]),
                     clip_f=float(lut_meta["clip_f"]), late_inn_boost=float(lut_meta.get("late_inn_boost", 0.0)),
                     w_logit=float(lut_meta.get("w_logit", 0.30)), g_fm=float(lut_meta.get("g_fm", 0.04)),
                     c_fm=float(lut_meta.get("c_fm", 0.025)))
    print("v40 current values:", DEFAULTS, flush=True)
    print(f"R-Platt current: T={R_PLATT_T} b={R_PLATT_B}", flush=True)

    data = {}
    for year in YEARS:
        d = np.load(f"{ROOT}/reports/v21_hypothesis_validation/v40_blend_preds_{year}.npz", allow_pickle=True)
        y = d["y"]; gt = d["gt"]; is_r = gt != "F"
        members = dict(m105=d["m105_logloss"], mfast=np.where(is_r, d["mfast_tuned"], d["mfast_prod"]),
                       mexp=d["mexp_logloss"], lgbm=d["lgbm"], hgb=d["hgb"])
        base_p = np.zeros_like(y)
        for k, mp in members.items():
            base_p += np.where(is_r, R_W[k], F_W[k]) * mp

        mdir = MODEL_DIRS[year]
        d7feats = json.load(open(f"{mdir}/depth7_feats.json")); d7m = CatBoostClassifier(); d7m.load_model(f"{mdir}/depth7_s19.cbm")
        h63feats = json.load(open(f"{mdir}/hgb63_feats.json")); h63m = pickle.load(open(f"{mdir}/hgb63.pkl", "rb"))
        vf = pd.read_parquet(f"{ROOT}/.val{year}_run/features_{year}.parquet")
        d7p = d7m.predict_proba(vf[d7feats])[:, 1]
        h63p = h63m.predict_proba(vf[h63feats])[:, 1]
        hand = vf["batter_hand"].to_numpy()
        full_base = true_full_base(base_p, d7p, h63p, is_r, hand)
        full_base = apply_offset(full_base, is_r)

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

        p_target = vf["pitcher_id"].astype(str).to_numpy()
        b_target = vf["batter_id"].astype(str).to_numpy()
        p_idx = np.array([p_map.get(k, -1) for k in p_target], dtype="int32")
        b_idx = np.array([b_map.get(k, -1) for k in b_target], dtype="int32")

        data[year] = dict(y=y, is_r=is_r, full_base=full_base, rows=rows, fm=(p_idx, b_idx, p_emb, b_emb))

    def eval_config(platt_T, platt_b, **lut_over):
        cfg = dict(DEFAULTS); cfg.update(lut_over)
        out = {}
        for year in YEARS:
            dd = data[year]
            p = apply_platt(dd["full_base"], dd["is_r"], platt_T, platt_b)
            p = apply_lut_fm(p, dd["rows"], dd["is_r"], lut_meta, lut_arrays, dd["fm"], **cfg)
            r_b = bss(dd["y"][dd["is_r"]], p[dd["is_r"]])
            all_b = bss(dd["y"], p)
            out[year] = (r_b, all_b)
        return out

    baseline = eval_config(R_PLATT_T, R_PLATT_B)
    print(f"\n=== baseline (current v40) === 2023 R={baseline[2023][0]:+.2f} ALL={baseline[2023][1]:+.2f}  "
          f"2024 R={baseline[2024][0]:+.2f} ALL={baseline[2024][1]:+.2f}", flush=True)

    print("\n--- R-Platt T sweep (b fixed) ---")
    for T in (0.7, 0.8, 0.85, 0.9034, 0.95, 1.0, 1.1):
        r = eval_config(T, R_PLATT_B)
        mark = " <- current" if abs(T - R_PLATT_T) < 1e-6 else ""
        print(f"  T={T:.4f}: 2023 R={r[2023][0]:+.2f}({r[2023][0]-baseline[2023][0]:+.2f}) "
              f"2024 R={r[2024][0]:+.2f}({r[2024][0]-baseline[2024][0]:+.2f}){mark}", flush=True)

    print("\n--- R-Platt b sweep (T fixed) ---")
    for b in (-0.02, -0.01, 0.0, 0.00695, 0.01, 0.02, 0.03):
        r = eval_config(R_PLATT_T, b)
        mark = " <- current" if abs(b - R_PLATT_B) < 1e-6 else ""
        print(f"  b={b:+.5f}: 2023 R={r[2023][0]:+.2f}({r[2023][0]-baseline[2023][0]:+.2f}) "
              f"2024 R={r[2024][0]:+.2f}({r[2024][0]-baseline[2024][0]:+.2f}){mark}", flush=True)

    # Fine joint search around the conservative no-sharpening region.  Report
    # both mean gain and worst-year gain so a one-year optimum is not mistaken
    # for a stable calibration choice.
    fine = []
    for T in np.round(np.arange(0.94, 1.0201, 0.005), 3):
        for b in np.round(np.arange(-0.005, 0.0201, 0.0025), 4):
            r = eval_config(float(T), float(b))
            d23 = r[2023][0] - baseline[2023][0]
            d24 = r[2024][0] - baseline[2024][0]
            fine.append(dict(T=float(T), b=float(b), d23_r=float(d23), d24_r=float(d24),
                             mean_gain=float((d23+d24)/2), worst_gain=float(min(d23,d24))))
    fine_mean = sorted(fine, key=lambda x: x["mean_gain"], reverse=True)
    fine_worst = sorted(fine, key=lambda x: x["worst_gain"], reverse=True)
    print("\n--- Fine joint top by mean gain ---")
    for x in fine_mean[:10]: print(x, flush=True)
    print("\n--- Fine joint top by worst-year gain ---")
    for x in fine_worst[:10]: print(x, flush=True)
    fine_out = ROOT / "reports" / "v21_hypothesis_validation" / "r_platt_fine_joint_2324.json"
    fine_out.write_text(json.dumps({"current": {"T": R_PLATT_T, "b": R_PLATT_B},
                                    "top_mean": fine_mean[:25], "top_worst": fine_worst[:25],
                                    "all": fine}, ensure_ascii=False, indent=2), encoding="utf-8")

    for axis, values in [
        ("alpha_scale", [3.0, 5.0, 7.0, 10.0, 15.0, 20.0]),
        ("gain_r", [0.0, 0.3, 0.5, 0.7, 0.85, 1.0]),
        ("gain_f", [0.0, 0.15, 0.3, 0.45, 0.6]),
        ("clip_r", [0.02, 0.035, 0.05, 0.07, 0.10]),
        ("clip_f", [0.02, 0.035, 0.05, 0.07, 0.10]),
        ("late_inn_boost", [0.0, 0.1, 0.2, 0.3, 0.4]),
        ("w_logit", [0.0, 0.15, 0.3, 0.45, 0.6]),
        ("g_fm", [0.0, 0.02, 0.04, 0.06, 0.08]),
        ("c_fm", [0.01, 0.0175, 0.025, 0.035, 0.05]),
    ]:
        print(f"\n--- LUT/FM axis: {axis} (current={DEFAULTS[axis]}) ---")
        for v in values:
            r = eval_config(R_PLATT_T, R_PLATT_B, **{axis: v})
            mark = " <- current" if abs(v - DEFAULTS[axis]) < 1e-9 else ""
            print(f"  {axis}={v}: 2023 R={r[2023][0]:+.2f}({r[2023][0]-baseline[2023][0]:+.2f}) ALL={r[2023][1]:+.2f}({r[2023][1]-baseline[2023][1]:+.2f})  "
                  f"2024 R={r[2024][0]:+.2f}({r[2024][0]-baseline[2024][0]:+.2f}) ALL={r[2024][1]:+.2f}({r[2024][1]-baseline[2024][1]:+.2f}){mark}", flush=True)


if __name__ == "__main__":
    main()
