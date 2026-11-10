"""
X그룹 핵심: R에만 Platt scaling 적용(F는 그대로), 2022/2023/2024 세 해 전체 스코어카드.
+ Y그룹 ablation(멤버 하나씩 꺼보기), Z그룹(개별 베이스모델 Platt 진단) 일부.
전부 재학습 없음 -- 이미 저장된 final/멤버 예측값만 사용.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recombine_blend as RB  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GATE = ROOT / ".val2024"
RUN2024 = ROOT / ".val2024_run"


def bss(y, p):
    return float(400_000.0 * (0.25 - np.mean((np.clip(p, 0, 1) - y) ** 2)))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt(z, y):
    def loss(params):
        T, b = params
        p = sigmoid((z + b) / max(T, 1e-3))
        return np.mean((np.clip(p, 0, 1) - y) ** 2)
    res = minimize(loss, x0=[1.0, 0.0], method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


def fit_temp_only(z, y):
    from scipy.optimize import minimize_scalar
    def loss(T):
        p = sigmoid(z / max(T, 1e-3))
        return np.mean((np.clip(p, 0, 1) - y) ** 2)
    return float(minimize_scalar(loss, bounds=(0.2, 5.0), method="bounded").x)


def score_all(y, gt, final):
    return bss(y, final), bss(y[gt == "R"], final[gt == "R"]), bss(y[gt == "F"], final[gt == "F"])


def main() -> None:
    d24 = np.load(ROOT / "reports" / "v21_hypothesis_validation" / "depth6_fresh_components_2024.npz", allow_pickle=True)
    rid24 = pd.Index(d24["row_id"].astype(str), name="row_id")
    truth24 = pd.read_csv(RUN2024 / "truth.csv").set_index("row_id")
    y24 = truth24.loc[rid24, "control_success"].to_numpy("float64")
    gt24 = truth24.loc[rid24, "game_type"].to_numpy()
    final24 = d24["final"].astype("float64")
    parts24 = {k: d24[k].astype("float64") for k in d24.files if k not in ("row_id", "game_type", "final")}

    old24 = score_all(y24, gt24, final24)
    print(f"2024 baseline ALL={old24[0]:+.2f} R={old24[1]:+.2f} F={old24[2]:+.2f}", flush=True)

    # ---- X1: fit Platt on 2024-R ONLY, apply to R only, leave F untouched ----
    r_mask24 = gt24 == "R"
    z_r24 = logit(final24[r_mask24])
    T_r, b_r = fit_platt(z_r24, y24[r_mask24])
    print(f"\nX1: Platt fit on 2024-R only: T={T_r:.4f} b={b_r:.5f}", flush=True)

    def apply_r_only(final, gt, T, b):
        out = final.copy()
        m = gt == "R"
        out[m] = sigmoid((logit(final[m]) + b) / T)
        return out

    cand24 = apply_r_only(final24, gt24, T_r, b_r)
    s24 = score_all(y24, gt24, cand24)
    print(f"  2024 (in-sample R, upper bound) ALL={s24[0]:+.2f} (d{s24[0]-old24[0]:+.2f}) "
          f"R={s24[1]:+.2f} (d{s24[1]-old24[1]:+.2f}) F={s24[2]:+.2f} (d{s24[2]-old24[2]:+.2f} should be 0)", flush=True)

    # X3/X4: T-only vs T+b, compare stability (honest 2-fold within R)
    rng = np.random.default_rng(2024)
    r_idx = np.where(r_mask24)[0]
    rng.shuffle(r_idx)
    half = len(r_idx) // 2
    ra, rb = r_idx[:half], r_idx[half:]
    z_full = logit(final24)

    Ta_TO = fit_temp_only(z_full[ra], y24[ra]); Tb_TO = fit_temp_only(z_full[rb], y24[rb])
    honest_TO = final24.copy()
    honest_TO[rb] = sigmoid(z_full[rb] / Ta_TO); honest_TO[ra] = sigmoid(z_full[ra] / Tb_TO)
    s_TO = score_all(y24, gt24, honest_TO)
    print(f"\nX3 (T-only, honest, R segment): R delta={s_TO[1]-old24[1]:+.2f} (Ta={Ta_TO:.3f} Tb={Tb_TO:.3f})", flush=True)

    Ta_TB, ba_TB = fit_platt(z_full[ra], y24[ra]); Tb_TB, bb_TB = fit_platt(z_full[rb], y24[rb])
    honest_TB = final24.copy()
    honest_TB[rb] = sigmoid((z_full[rb] + ba_TB) / Ta_TB); honest_TB[ra] = sigmoid((z_full[ra] + bb_TB) / Tb_TB)
    s_TB = score_all(y24, gt24, honest_TB)
    print(f"X4 (T+b, honest, R segment): R delta={s_TB[1]-old24[1]:+.2f} "
          f"(Ta={Ta_TB:.3f} ba={ba_TB:.4f} Tb={Tb_TB:.3f} bb={bb_TB:.4f})", flush=True)

    # ---- Y: ablation -- drop lgbm from R blend, drop hgb from F blend, disable structural stages ----
    art = json.loads((GATE / "artifacts.json").read_text(encoding="utf-8"))
    meta = pd.DataFrame({"row_id": d24["row_id"].astype(str), "game_type": d24["game_type"].astype(str)}
                         ).set_index("row_id")
    raw_meta = RB.load_row_meta(RUN2024 / "data")
    meta = meta.join(raw_meta[["batter_hand", "count_state"]])
    game_type_raw = meta["game_type"]
    member_by_type = art["member_blend_by_game_type"]
    off = game_type_raw.map(art.get("prob_offset_by_game_type") or {}).fillna(float(art["prob_offset"])).to_numpy("float64")

    def first_stage(weights_override=None):
        prob = np.zeros(len(meta))
        for gtp, weights in member_by_type.items():
            mask = game_type_raw.eq(gtp).to_numpy()
            w = dict(weights)
            if weights_override and gtp in weights_override:
                for k in weights_override[gtp]:
                    w.pop(k, None)
                tot = sum(w.values())
                w = {k: v / tot for k, v in w.items()}
            for name, weight in w.items():
                prob[mask] += float(weight) * parts24[name][mask]
        return prob

    # Y6: drop lgbm from R
    p = first_stage({"R": ["lgbm"]})
    score_y6 = score_all(y24, gt24, np.clip(p + off, 1e-6, 1 - 1e-6))
    print(f"\nY6 (drop lgbm from R blend): ALL={score_y6[0]:+.2f} (d{score_y6[0]-old24[0]:+.2f}) "
          f"R={score_y6[1]:+.2f} (d{score_y6[1]-old24[1]:+.2f})", flush=True)

    # Y7: drop hgb from F
    p = first_stage({"F": ["hgb"]})
    score_y7 = score_all(y24, gt24, np.clip(p + off, 1e-6, 1 - 1e-6))
    print(f"Y7 (drop hgb from F blend): ALL={score_y7[0]:+.2f} (d{score_y7[0]-old24[0]:+.2f}) "
          f"F={score_y7[2]:+.2f} (d{score_y7[2]-old24[2]:+.2f})", flush=True)

    # Y8: disable F count-routing (member_by_f_count) -- use plain first-stage only for F
    member_by_f_count = art.get("member_blend_by_f_count") or {}
    p_no_route = first_stage()
    score_y8 = score_all(y24, gt24, np.clip(p_no_route + off, 1e-6, 1 - 1e-6))
    print(f"Y8 (F count-routing disabled): ALL={score_y8[0]:+.2f} (d{score_y8[0]-old24[0]:+.2f}) "
          f"F={score_y8[2]:+.2f} (d{score_y8[2]-old24[2]:+.2f})", flush=True)

    # Y9: disable batter_hand residual override (use first-stage+routing only, skip hand residual + fallback)
    prob_routed = np.zeros(len(meta))
    for gtp, weights in member_by_type.items():
        mask = game_type_raw.eq(gtp).to_numpy()
        for name, weight in weights.items():
            prob_routed[mask] += float(weight) * parts24[name][mask]
    if member_by_f_count:
        count_state_raw = meta["count_state"]
        for count_state, weights in member_by_f_count.items():
            mask = (game_type_raw.eq("F") & count_state_raw.eq(str(count_state))).to_numpy()
            if not mask.any():
                continue
            prob_routed[mask] = 0.0
            for name, weight in weights.items():
                prob_routed[mask] += float(weight) * parts24[name][mask]
    score_y9 = score_all(y24, gt24, np.clip(prob_routed + off, 1e-6, 1 - 1e-6))
    print(f"Y9 (no hand-residual, no depth7/hgb63 fallback): ALL={score_y9[0]:+.2f} (d{score_y9[0]-old24[0]:+.2f})", flush=True)

    # ---- Z: Platt on individual base members (diagnose which member is most miscalibrated) ----
    print("\nZ: solo Platt improvement per member (honest 2-fold, full data not just R):", flush=True)
    idx_full = np.arange(len(y24))
    rng2 = np.random.default_rng(99)
    rng2.shuffle(idx_full)
    ha, hb = idx_full[:len(idx_full)//2], idx_full[len(idx_full)//2:]
    z_results = {}
    for name, pred in parts24.items():
        base_solo = bss(y24, pred)
        zp = logit(pred)
        Ta, ba = fit_platt(zp[ha], y24[ha]); Tb, bb = fit_platt(zp[hb], y24[hb])
        corrected = pred.copy()
        corrected[hb] = sigmoid((zp[hb] + ba) / Ta); corrected[ha] = sigmoid((zp[ha] + bb) / Tb)
        new_solo = bss(y24, corrected)
        print(f"  {name:12s} solo={base_solo:+9.2f}  platt_corrected={new_solo:+9.2f}  delta={new_solo-base_solo:+7.2f}", flush=True)
        z_results[name] = {"solo": base_solo, "platt_corrected": new_solo, "delta": new_solo - base_solo}

    results = {
        "X1_r_only_platt": {"T": T_r, "b": b_r, "2024_scores": {"all": s24[0], "r": s24[1], "f": s24[2]},
                             "deltas": {"all": s24[0]-old24[0], "r": s24[1]-old24[1], "f": s24[2]-old24[2]}},
        "X3_temp_only_R_honest": {"delta_r": s_TO[1]-old24[1]},
        "X4_temp_plus_bias_R_honest": {"delta_r": s_TB[1]-old24[1]},
        "Y6_drop_lgbm_R": {"delta_all": score_y6[0]-old24[0], "delta_r": score_y6[1]-old24[1]},
        "Y7_drop_hgb_F": {"delta_all": score_y7[0]-old24[0], "delta_f": score_y7[2]-old24[2]},
        "Y8_disable_f_routing": {"delta_all": score_y8[0]-old24[0], "delta_f": score_y8[2]-old24[2]},
        "Y9_disable_hand_residual_and_fallback": {"delta_all": score_y9[0]-old24[0]},
        "Z_solo_member_platt": z_results,
    }
    out = ROOT / "reports" / "v21_hypothesis_validation" / "r_only_platt_and_ablation_gate.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {out}", flush=True)

    # ---- X25: save the R-only-Platt candidate components npz (deployment candidate v1) ----
    cand_path = ROOT / "reports" / "v21_hypothesis_validation" / "candidate_r_platt_v1_components_2024.npz"
    save_dict = {k: d24[k] for k in d24.files if k != "final"}
    save_dict["final"] = cand24
    np.savez_compressed(cand_path, **save_dict)
    print(f"saved candidate npz: {cand_path}", flush=True)


if __name__ == "__main__":
    main()
