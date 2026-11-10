"""
H3(Platt scaling)이 2024에서 ALL/R/F 다 양수였음 (+8.35/+6.55/+21.81, honest 2-fold).
이번엔: 2024 전체로 Platt(T,b) 피팅(배포 시나리오) -> 그 파라미터를 2023(전혀 다른 해,
독립적 일반화 체크)에 그대로 적용해서 2023도 개선되는지 확인. 2023을 피팅에 전혀
안 썼으므로 causal한 일반화 테스트.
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
    y23, gt23, final23 = load_year(ROOT / "oof2023" / "components.npz", ROOT / ".val2023_run" / "truth.csv")

    old24 = bss(y24, final24)
    old24_r, old24_f = bss(y24[gt24 == "R"], final24[gt24 == "R"]), bss(y24[gt24 == "F"], final24[gt24 == "F"])
    old23 = bss(y23, final23)
    old23_r, old23_f = bss(y23[gt23 == "R"], final23[gt23 == "R"]), bss(y23[gt23 == "F"], final23[gt23 == "F"])
    print(f"2024 baseline ALL={old24:+.2f} R={old24_r:+.2f} F={old24_f:+.2f}", flush=True)
    print(f"2023 baseline ALL={old23:+.2f} R={old23_r:+.2f} F={old23_f:+.2f}", flush=True)

    # Fit Platt on ALL of 2024 (deploy scenario), apply to 2023 untouched (generalization test).
    z24 = logit(final24)
    T, b = fit_platt(z24, y24)
    print(f"\nPlatt fit on full 2024: T={T:.4f} b={b:.5f}", flush=True)

    new24 = sigmoid((z24 + b) / T)
    new24_all = bss(y24, new24)
    new24_r, new24_f = bss(y24[gt24 == "R"], new24[gt24 == "R"]), bss(y24[gt24 == "F"], new24[gt24 == "F"])
    print(f"2024 (in-sample fit, upper bound not honest) ALL={new24_all:+.2f} "
          f"(delta {new24_all-old24:+.2f}) R={new24_r:+.2f} F={new24_f:+.2f}", flush=True)

    z23 = logit(final23)
    new23 = sigmoid((z23 + b) / T)
    new23_all = bss(y23, new23)
    new23_r, new23_f = bss(y23[gt23 == "R"], new23[gt23 == "R"]), bss(y23[gt23 == "F"], new23[gt23 == "F"])
    delta23 = new23_all - old23
    print(f"\n2023 (2024-fitted params applied, GENUINE OUT-OF-SAMPLE) "
          f"ALL={new23_all:+.2f} (delta {delta23:+.2f}) R={new23_r:+.2f} F={new23_f:+.2f}", flush=True)
    print(f"  2023 R delta={new23_r-old23_r:+.2f}  F delta={new23_f-old23_f:+.2f}", flush=True)

    out = {
        "platt_T": T, "platt_b": b,
        "2024_insample": {"all": new24_all, "r": new24_r, "f": new24_f,
                           "delta_all": new24_all - old24, "delta_r": new24_r - old24_r, "delta_f": new24_f - old24_f},
        "2023_outofsample": {"all": new23_all, "r": new23_r, "f": new23_f,
                              "delta_all": delta23, "delta_r": new23_r - old23_r, "delta_f": new23_f - old23_f},
    }
    outp = ROOT / "reports" / "v21_hypothesis_validation" / "platt_generalize_2023_gate.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved {outp}", flush=True)


if __name__ == "__main__":
    main()
