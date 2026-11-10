"""
II/JJ/LL 그룹 핵심: R-only Platt(T=0.9034, b=0.00695, 2024 R 전체로 피팅) 후보를
2022/2023/2024 세 해에 전부 적용한 최종 스코어카드 + pitcher-cluster 부트스트랩(프로젝트
표준 방식, row-level 아님) + R오프셋과 Platt(T,b) 조인트 3파라미터 최적화.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent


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


def pitcher_bootstrap_ci(pitcher_id: np.ndarray, gain: np.ndarray, seed: int = 7401, n_boot: int = 400):
    df = pd.DataFrame({"pitcher_id": pitcher_id, "gain": gain})
    grouped = df.groupby("pitcher_id", observed=True)["gain"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot, dtype="float64")
    for i in range(n_boot):
        sample = rng.integers(0, len(grouped), len(grouped))
        chosen = grouped.iloc[sample]
        values[i] = chosen["sum"].sum() / chosen["count"].sum()
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)), float(values.mean())


def load_year_full(baseline_path, truth_path):
    d = np.load(baseline_path, allow_pickle=True)
    rid = pd.Index(d["row_id"].astype(str), name="row_id")
    truth_idx = pd.read_csv(truth_path).set_index("row_id")
    y = truth_idx.loc[rid, "control_success"].to_numpy("float64")
    gt = truth_idx.loc[rid, "game_type"].to_numpy()
    final = d["final"].astype("float64")
    return y, gt, final, rid


def main() -> None:
    T_r, b_r = 0.9034, 0.00695  # fit on full 2024-R (X1 result)

    results = {}
    print(f"Applying fixed R-Platt (T={T_r}, b={b_r}, fit on 2024-R) to all three years:\n", flush=True)

    # ---- 2024 ----
    y24, gt24, final24, rid24 = load_year_full(
        ROOT / "reports" / "v21_hypothesis_validation" / "depth6_fresh_components_2024.npz",
        ROOT / ".val2024_run" / "truth.csv")
    old24_all, old24_r, old24_f = bss(y24, final24), bss(y24[gt24=="R"], final24[gt24=="R"]), bss(y24[gt24=="F"], final24[gt24=="F"])
    cand24 = final24.copy()
    m = gt24 == "R"
    cand24[m] = sigmoid((logit(final24[m]) + b_r) / T_r)
    new24_all, new24_r = bss(y24, cand24), bss(y24[m], cand24[m])
    print(f"2024: baseline ALL={old24_all:+.2f} R={old24_r:+.2f} F={old24_f:+.2f}  "
          f"-> candidate ALL={new24_all:+.2f} (d{new24_all-old24_all:+.2f}) R={new24_r:+.2f} (d{new24_r-old24_r:+.2f})", flush=True)
    results["2024"] = {"baseline": {"all": old24_all, "r": old24_r, "f": old24_f},
                        "candidate": {"all": new24_all, "r": new24_r},
                        "delta_all": new24_all - old24_all, "delta_r": new24_r - old24_r}

    # ---- 2023 ----
    y23, gt23, final23, rid23 = load_year_full(ROOT / "oof2023" / "components.npz", ROOT / ".val2023_run" / "truth.csv")
    old23_all, old23_r, old23_f = bss(y23, final23), bss(y23[gt23=="R"], final23[gt23=="R"]), bss(y23[gt23=="F"], final23[gt23=="F"])
    cand23 = final23.copy()
    m3 = gt23 == "R"
    cand23[m3] = sigmoid((logit(final23[m3]) + b_r) / T_r)
    new23_all, new23_r = bss(y23, cand23), bss(y23[m3], cand23[m3])
    print(f"2023: baseline ALL={old23_all:+.2f} R={old23_r:+.2f} F={old23_f:+.2f}  "
          f"-> candidate ALL={new23_all:+.2f} (d{new23_all-old23_all:+.2f}) R={new23_r:+.2f} (d{new23_r-old23_r:+.2f})", flush=True)
    results["2023"] = {"baseline": {"all": old23_all, "r": old23_r, "f": old23_f},
                        "candidate": {"all": new23_all, "r": new23_r},
                        "delta_all": new23_all - old23_all, "delta_r": new23_r - old23_r}

    # ---- 2022 ----
    df22 = pd.read_csv(ROOT / "oof2022" / "oof_2022_holdout.csv.gz")
    y22 = df22["control_success"].to_numpy("float64")
    gt22 = df22["game_type"].astype(str).to_numpy()
    final22 = df22["final"].to_numpy("float64")
    old22_all, old22_r, old22_f = bss(y22, final22), bss(y22[gt22=="R"], final22[gt22=="R"]), bss(y22[gt22=="F"], final22[gt22=="F"])
    cand22 = final22.copy()
    m2 = gt22 == "R"
    cand22[m2] = sigmoid((logit(final22[m2]) + b_r) / T_r)
    new22_all, new22_r = bss(y22, cand22), bss(y22[m2], cand22[m2])
    print(f"2022: baseline ALL={old22_all:+.2f} R={old22_r:+.2f} F={old22_f:+.2f}  "
          f"-> candidate ALL={new22_all:+.2f} (d{new22_all-old22_all:+.2f}) R={new22_r:+.2f} (d{new22_r-old22_r:+.2f})", flush=True)
    results["2022"] = {"baseline": {"all": old22_all, "r": old22_r, "f": old22_f},
                        "candidate": {"all": new22_all, "r": new22_r},
                        "delta_all": new22_all - old22_all, "delta_r": new22_r - old22_r}

    all_r_deltas = [results[y]["delta_r"] for y in ("2022", "2023", "2024")]
    print(f"\n=== R delta across all 3 years: {all_r_deltas} -- all positive: {all(d>0 for d in all_r_deltas)} ===", flush=True)

    # ---- pitcher-cluster bootstrap CI (2024, project-standard method) ----
    print("\n=== pitcher-cluster bootstrap CI (2024, R segment) ===", flush=True)
    test_csv = pd.read_csv(ROOT / ".val2024_run" / "data" / "test.csv", encoding="utf-8-sig",
                            usecols=["row_id", "pitcher_id"])
    test_csv["row_id"] = test_csv["row_id"].astype(str)
    pid_map = test_csv.set_index("row_id")["pitcher_id"]
    pitcher_id_r = pid_map.reindex(rid24[gt24 == "R"]).to_numpy()
    y_r = y24[gt24 == "R"]
    old_r_pred = final24[gt24 == "R"]
    new_r_pred = cand24[gt24 == "R"]
    gain = 400_000.0 * ((old_r_pred - y_r) ** 2 - (new_r_pred - y_r) ** 2)
    ci_low, ci_high, mean_gain = pitcher_bootstrap_ci(pitcher_id_r, gain)
    print(f"  pitcher-cluster bootstrap: mean={mean_gain:+.2f} 95%CI=[{ci_low:+.2f},{ci_high:+.2f}] "
          f"excludes_zero={ci_low > 0}", flush=True)
    results["pitcher_bootstrap_2024_R"] = {"mean": mean_gain, "ci_low": ci_low, "ci_high": ci_high,
                                             "excludes_zero": ci_low > 0}

    # ---- joint 3-param optimization: R offset + Platt(T,b) together (honest 2-fold on 2024-R) ----
    print("\n=== joint R-offset + Platt(T,b) 3-param optimization (honest 2-fold, 2024-R) ===", flush=True)
    cur_r_off = -0.01
    pre_offset_r = final24[gt24 == "R"] - cur_r_off  # back out current fixed offset
    z_pre = logit(pre_offset_r)
    rng = np.random.default_rng(2024)
    n_r = len(y_r)
    idx = rng.permutation(n_r)
    half = n_r // 2
    fa, fb = idx[:half], idx[half:]

    def fit_joint(z, y):
        def loss(params):
            T, b, off = params
            p = sigmoid((z + b) / max(T, 1e-3)) + off
            return np.mean((np.clip(p, 0, 1) - y) ** 2)
        res = minimize(loss, x0=[1.0, 0.0, cur_r_off], method="Nelder-Mead")
        return res.x

    Ta, ba, offa = fit_joint(z_pre[fa], y_r[fa])
    Tb, bb, offb = fit_joint(z_pre[fb], y_r[fb])
    joint_pred = old_r_pred.copy()
    joint_pred[fb] = np.clip(sigmoid((z_pre[fb] + ba) / Ta) + offa, 1e-6, 1 - 1e-6)
    joint_pred[fa] = np.clip(sigmoid((z_pre[fa] + bb) / Tb) + offb, 1e-6, 1 - 1e-6)
    joint_score = bss(y_r, joint_pred)
    print(f"  fold A params: T={Ta:.4f} b={ba:.5f} off={offa:.5f}", flush=True)
    print(f"  fold B params: T={Tb:.4f} b={bb:.5f} off={offb:.5f}", flush=True)
    print(f"  joint-optimized R BSS={joint_score:+.2f} (delta vs baseline R {joint_score-old24_r:+.2f}, "
          f"vs Platt-only-R {joint_score-new24_r:+.2f})", flush=True)
    results["joint_offset_platt_R"] = {
        "score": joint_score, "delta_vs_baseline": joint_score - old24_r, "delta_vs_platt_only": joint_score - new24_r}

    out = ROOT / "reports" / "v21_hypothesis_validation" / "r_platt_final_scorecard.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {out}", flush=True)


if __name__ == "__main__":
    main()
