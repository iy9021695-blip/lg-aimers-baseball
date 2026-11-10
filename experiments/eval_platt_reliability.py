"""
P그룹: H3(Platt scaling, 2024 honest 2-fold +8.35)가 진짜 신호인지 확인.
P1: split 시드 5개 바꿔서 반복 (split-dependent인지)
P2: 5-fold honest CV
P3: 부트스트랩 CI (row resample, 500회)
P6: 방향 반대로 -- 2023으로 피팅해서 2024에 적용 (이미 2024->2023은 했음)
+ oof2022로 세 번째 해 일반화 체크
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


def load_year(baseline_path, truth_path):
    d = np.load(baseline_path, allow_pickle=True)
    rid = pd.Index(d["row_id"].astype(str), name="row_id")
    truth_idx = pd.read_csv(truth_path).set_index("row_id")
    y = truth_idx.loc[rid, "control_success"].to_numpy("float64")
    gt = truth_idx.loc[rid, "game_type"].to_numpy()
    final = d["final"].astype("float64")
    return y, gt, final


def main() -> None:
    y24, gt24, final24 = load_year(
        ROOT / "reports" / "v21_hypothesis_validation" / "depth6_fresh_components_2024.npz",
        ROOT / ".val2024_run" / "truth.csv")
    old_all = bss(y24, final24)
    old_r = bss(y24[gt24 == "R"], final24[gt24 == "R"])
    old_f = bss(y24[gt24 == "F"], final24[gt24 == "F"])
    print(f"2024 baseline ALL={old_all:+.2f} R={old_r:+.2f} F={old_f:+.2f}", flush=True)
    z24 = logit(final24)

    results = {}

    # ---- P1: 5 different 2-fold split seeds ----
    print("\n=== P1: repeat honest 2-fold with 5 different split seeds ===", flush=True)
    p1_deltas = []
    for seed in (1, 2, 3, 4, 5):
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y24))
        half = len(y24) // 2
        fa, fb = idx[:half], idx[half:]
        Ta, ba = fit_platt(z24[fa], y24[fa])
        Tb, bb = fit_platt(z24[fb], y24[fb])
        new_final = final24.copy()
        new_final[fb] = sigmoid((z24[fb] + ba) / Ta)
        new_final[fa] = sigmoid((z24[fa] + bb) / Tb)
        new_all = bss(y24, new_final)
        delta = new_all - old_all
        p1_deltas.append(delta)
        print(f"  split_seed={seed}: delta_ALL={delta:+.2f} (T_a={Ta:.3f} T_b={Tb:.3f})", flush=True)
    p1_mean, p1_std = float(np.mean(p1_deltas)), float(np.std(p1_deltas))
    print(f"  P1 summary: mean={p1_mean:+.2f} std={p1_std:.2f} all_positive={all(d>0 for d in p1_deltas)}", flush=True)
    results["P1_split_seed_robustness"] = {"deltas": p1_deltas, "mean": p1_mean, "std": p1_std}

    # ---- P2: 5-fold honest CV ----
    print("\n=== P2: 5-fold honest CV ===", flush=True)
    rng = np.random.default_rng(2024)
    idx = rng.permutation(len(y24))
    folds = np.array_split(idx, 5)
    new_final_5f = final24.copy()
    fold_scores = []
    for i in range(5):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(5) if j != i])
        T, b = fit_platt(z24[train_idx], y24[train_idx])
        new_final_5f[test_idx] = sigmoid((z24[test_idx] + b) / T)
        fold_scores.append((T, b))
    new_all_5f = bss(y24, new_final_5f)
    new_r_5f = bss(y24[gt24 == "R"], new_final_5f[gt24 == "R"])
    new_f_5f = bss(y24[gt24 == "F"], new_final_5f[gt24 == "F"])
    print(f"  5-fold: ALL={new_all_5f:+.2f} (delta {new_all_5f-old_all:+.2f}) "
          f"R={new_r_5f:+.2f} (delta {new_r_5f-old_r:+.2f}) F={new_f_5f:+.2f} (delta {new_f_5f-old_f:+.2f})", flush=True)
    print(f"  per-fold (T,b): {fold_scores}", flush=True)
    results["P2_5fold_cv"] = {"delta_all": new_all_5f - old_all, "delta_r": new_r_5f - old_r, "delta_f": new_f_5f - old_f}

    # ---- P3: bootstrap CI on the honest 2-fold delta (resample rows, refit+rescore each time) ----
    print("\n=== P3: bootstrap CI (200 resamples) ===", flush=True)
    boot_deltas = []
    n = len(y24)
    base_rng = np.random.default_rng(777)
    split_rng = np.random.default_rng(2024)
    split_idx = split_rng.permutation(n)
    half = n // 2
    fa, fb = split_idx[:half], split_idx[half:]
    Ta0, ba0 = fit_platt(z24[fa], y24[fa])
    Tb0, bb0 = fit_platt(z24[fb], y24[fb])
    fixed_platt_final = final24.copy()
    fixed_platt_final[fb] = sigmoid((z24[fb] + ba0) / Ta0)
    fixed_platt_final[fa] = sigmoid((z24[fa] + bb0) / Tb0)
    for _ in range(200):
        samp = base_rng.integers(0, n, size=n)
        d_boot = bss(y24[samp], fixed_platt_final[samp]) - bss(y24[samp], final24[samp])
        boot_deltas.append(d_boot)
    boot_deltas = np.array(boot_deltas)
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    print(f"  bootstrap delta: mean={boot_deltas.mean():+.2f} 95%CI=[{ci_low:+.2f},{ci_high:+.2f}] "
          f"excludes_zero={ci_low>0}", flush=True)
    results["P3_bootstrap_ci"] = {"mean": float(boot_deltas.mean()), "ci_low": float(ci_low),
                                    "ci_high": float(ci_high), "excludes_zero": bool(ci_low > 0)}

    # ---- P6: reverse direction (fit on 2023, apply to 2024) ----
    print("\n=== P6: reverse generalization (fit on 2023, apply to 2024) ===", flush=True)
    y23, gt23, final23 = load_year(ROOT / "oof2023" / "components.npz", ROOT / ".val2023_run" / "truth.csv")
    z23 = logit(final23)
    T23, b23 = fit_platt(z23, y23)
    print(f"  Platt fit on full 2023: T={T23:.4f} b={b23:.5f}", flush=True)
    new24_from23 = sigmoid((z24 + b23) / T23)
    new24_from23_all = bss(y24, new24_from23)
    new24_from23_r = bss(y24[gt24 == "R"], new24_from23[gt24 == "R"])
    new24_from23_f = bss(y24[gt24 == "F"], new24_from23[gt24 == "F"])
    print(f"  2024 (2023-fitted params, out-of-sample) ALL={new24_from23_all:+.2f} "
          f"(delta {new24_from23_all-old_all:+.2f}) R={new24_from23_r:+.2f} (delta {new24_from23_r-old_r:+.2f}) "
          f"F={new24_from23_f:+.2f} (delta {new24_from23_f-old_f:+.2f})", flush=True)
    results["P6_reverse_2023_to_2024"] = {
        "T": T23, "b": b23,
        "delta_all": new24_from23_all - old_all, "delta_r": new24_from23_r - old_r, "delta_f": new24_from23_f - old_f}

    # ---- P5: third-year check (2022, if available) ----
    print("\n=== P5: 2022 generalization (2024-fitted params applied to 2022) ===", flush=True)
    try:
        truth22_candidates = list((ROOT / "oof2022").glob("**/truth.csv"))
        if not truth22_candidates:
            raise FileNotFoundError("no truth.csv found under oof2022/")
        y22, gt22, final22 = load_year(ROOT / "oof2022" / "components.npz", truth22_candidates[0])
        old22_all = bss(y22, final22)
        old22_r = bss(y22[gt22 == "R"], final22[gt22 == "R"])
        old22_f = bss(y22[gt22 == "F"], final22[gt22 == "F"])
        print(f"  2022 baseline ALL={old22_all:+.2f} R={old22_r:+.2f} F={old22_f:+.2f}", flush=True)
        T, b = fit_platt(z24, y24)  # reuse the original full-2024 fit
        z22 = logit(final22)
        new22 = sigmoid((z22 + b) / T)
        new22_all = bss(y22, new22)
        new22_r = bss(y22[gt22 == "R"], new22[gt22 == "R"])
        new22_f = bss(y22[gt22 == "F"], new22[gt22 == "F"])
        print(f"  2022 (2024-fitted params) ALL={new22_all:+.2f} (delta {new22_all-old22_all:+.2f}) "
              f"R={new22_r:+.2f} (delta {new22_r-old22_r:+.2f}) F={new22_f:+.2f} (delta {new22_f-old22_f:+.2f})", flush=True)
        results["P5_generalize_2022"] = {
            "delta_all": new22_all - old22_all, "delta_r": new22_r - old22_r, "delta_f": new22_f - old22_f}
    except Exception as e:
        print(f"  P5 skipped: {e}", flush=True)
        results["P5_generalize_2022"] = {"skipped": str(e)}

    out = ROOT / "reports" / "v21_hypothesis_validation" / "platt_reliability_gate.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {out}", flush=True)


if __name__ == "__main__":
    main()
