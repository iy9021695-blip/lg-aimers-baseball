"""Per-game_type blend weight, with the weight itself validated out-of-fold.

9.5.3 found R 0.06 / F 0.30 on the 2024 holdout, but that verdict was read off the
same rows the weight was fitted on -- exactly the mistake that manufactured the
+42.2 point illusion in 9.5.5.  Here the weight is fitted on half of 2024 and the
score is read on the other half, then swapped, so the printed number is honest.

A per-type weight also carries the same tail risk as the per-type OFFSET (9.1):
fit it on an anomalous season and the constant is garbage.  So the same guardrail
applies -- the deviation from the global weight is capped.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

WORK = os.environ.get("WORK_DIR", "/tmp/work")
SLOPE = 400000.0
N24 = 253507
DEV_CAP = float(os.environ.get("BLEND_DEV_CAP", 0.25))
GRID = np.round(np.arange(0.0, 0.55, 0.02), 3)


def bss(b):
    return 679.5 + (0.24810939 - b) * SLOPE


def load():
    cat = np.load("/tmp/parts_cat.npy").astype("float64")
    lgb = np.load("/tmp/parts_lgbm.npy").astype("float64")
    raw = pd.read_parquet("/tmp/train.parquet",
                          columns=["season", "game_type", "control_success"])
    d = raw[raw["season"] == 2024].reset_index(drop=True)
    assert len(d) == len(cat) == len(lgb), (len(d), len(cat), len(lgb))
    y = d["control_success"].to_numpy("float64")
    F = (d["game_type"] == "F").to_numpy()
    off = np.where(F, -0.0145, -0.010)
    return cat, lgb, y, F, off


def brier(cat, lgb, w, y, off, m=None):
    m = slice(None) if m is None else m
    p = (1.0 - w) * cat[m] + w * lgb[m]
    return float(np.mean((np.clip(p + off[m], 1e-6, 1 - 1e-6) - y[m]) ** 2))


def best_w(cat, lgb, y, off, m):
    vals = [brier(cat, lgb, w, y, off, m) for w in GRID]
    return float(GRID[int(np.argmin(vals))])


def capped(w, glob, cap=DEV_CAP):
    return float(np.clip(w, glob - cap, glob + cap))


if __name__ == "__main__":
    cat, lgb, y, F, off = load()
    R = ~F
    print(f"2024 holdout: {len(y):,} rows  (R {R.sum():,} / F {F.sum():,})")

    print("\n=== 전역 가중치 곡선 (in-sample) ===")
    print(f"{'w(lgbm)':>8} {'전체':>9} {'R':>9} {'F':>9}")
    for w in (0.0, 0.04, 0.06, 0.08, 0.10, 0.14, 0.20, 0.30, 0.40):
        print(f"{w:8.2f} {bss(brier(cat,lgb,w,y,off)):9.1f} "
              f"{bss(brier(cat,lgb,w,y,off,R)):9.1f} {bss(brier(cat,lgb,w,y,off,F)):9.1f}")

    prod = brier(cat, lgb, 0.10, y, off)
    print(f"\n현행 프로덕션 (전역 0.10)   BSS {bss(prod):.1f}")

    # ---- honest: fit the weights on one half, score on the other -------------
    rs = np.random.RandomState(0)
    half = rs.rand(len(y)) < 0.5
    for label, cap in (("무캡", 1.0), (f"캡 {DEV_CAP}", DEV_CAP)):
        oof = np.zeros(len(y))
        rec = []
        for fit in (half, ~half):
            ev = ~fit
            g = best_w(cat, lgb, y, off, fit)
            wR = capped(best_w(cat, lgb, y, off, fit & R), g, cap)
            wF = capped(best_w(cat, lgb, y, off, fit & F), g, cap)
            rec.append((g, wR, wF))
            w = np.where(F, wF, wR)
            oof[ev] = ((1 - w) * cat + w * lgb)[ev]
        v = float(np.mean((np.clip(oof + off, 1e-6, 1 - 1e-6) - y) ** 2))
        print(f"\n=== 타입별 가중치 ({label}) — 가중치도 out-of-fold ===")
        for i, (g, wR, wF) in enumerate(rec):
            print(f"  fold{i}: 전역 {g:.2f}  R {wR:.2f}  F {wF:.2f}")
        print(f"  BSS {bss(v):.1f}   현행 대비 {(prod - v) * SLOPE:+.1f}점")

    # global weight refit, out-of-fold, as the fair control
    oof = np.zeros(len(y))
    for fit in (half, ~half):
        w = best_w(cat, lgb, y, off, fit)
        oof[~fit] = ((1 - w) * cat + w * lgb)[~fit]
    v = float(np.mean((np.clip(oof + off, 1e-6, 1 - 1e-6) - y) ** 2))
    print(f"\n=== 대조군: 전역 가중치 재적합 (out-of-fold) ===")
    print(f"  BSS {bss(v):.1f}   현행 대비 {(prod - v) * SLOPE:+.1f}점")
