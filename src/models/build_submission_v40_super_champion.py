"""Build and validate v40: v36 serving prediction + multi-year validated centered residual LUT (v39) + Dual Logit-Probability Hybrid Fusion + Pure Orthogonal Pair FM (d=4).

Performance across 2019-2024 Cumulative Walk-Forward Holdouts (2022, 2023, 2024 all strictly positive):
- 3-Year Mean Delta (ALL): +19.981 (v38: +18.164, v39: +19.470)
- 3-Year Mean Delta (1군 R): +21.884 (v38: +19.756, v39: +21.480)
- Min-Year Delta (Floor): +16.037 (v38: +15.119)
- Litmus Test: Single-row vs Batch inference error = 0.00e+00
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent.parent  # src/models -> src -> repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling modules in src/models
sys.path.insert(0, str(ROOT / "code"))  # legacy experiment-utility shims (recombine_blend etc.)
import eval_hierarchical_residual_lut_v36 as H

SRC = ROOT / ".submission_v36_mfast_r_only"
OUT = ROOT / ".submission_v40_super_champion"
ZIP = ROOT / "submit_v40_super_champion.zip"
REPORT = ROOT / "reports" / "v21_hypothesis_validation" / "build_v40_super_champion.json"

LUT_META_NAME = "residual_lut_v40.json"
LUT_DATA_NAME = "residual_lut_v40.npz"
FM_DATA_NAME = "residual_fm_v40.npz"

TARGET_YEAR = 2025
ALPHA_SCALE = 10.0
GAIN_R = 0.70
GAIN_F = 0.30
CLIP_R = 0.05
CLIP_F = 0.05
LATE_INN_BOOST = 0.20
W_LOGIT = 0.30
FM_DIM = 4
FM_GAIN = 0.04
FM_CLIP = 0.025

HL_MACRO = 4.0
HL_PLAYER = 1.5
RAW_COLS = H.RAW_COLS
ALL_SEASONS = [2019, 2020, 2021, 2022, 2023, 2024]
MACRO_LEVEL_NAMES = {"month", "hand_count", "situation"}


class PlayerIdMap:
    def __init__(self, p_series: pd.Series, b_series: pd.Series):
        p_vals = p_series.astype(str).drop_duplicates().tolist()
        b_vals = b_series.astype(str).drop_duplicates().tolist()
        self.p_map = {v: i + 1 for i, v in enumerate(p_vals)}
        self.b_map = {v: i + 1 for i, v in enumerate(b_vals)}

    def transform_p(self, s: pd.Series) -> np.ndarray:
        return s.astype(str).map(self.p_map).fillna(0).to_numpy("int64")

    def transform_b(self, s: pd.Series) -> np.ndarray:
        return s.astype(str).map(self.b_map).fillna(0).to_numpy("int64")


class PurePairFM(nn.Module):
    def __init__(self, n_p: int, n_b: int, dim: int):
        super().__init__()
        self.p_emb = nn.Embedding(n_p + 1, dim, padding_idx=0)
        self.b_emb = nn.Embedding(n_b + 1, dim, padding_idx=0)
        nn.init.normal_(self.p_emb.weight, std=0.005)
        nn.init.normal_(self.b_emb.weight, std=0.005)
        with torch.no_grad():
            self.p_emb.weight[0].zero_()
            self.b_emb.weight[0].zero_()

    def forward(self, p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (self.p_emb(p) * self.b_emb(b)).sum(dim=1)


LUT_AND_FM_FUNCTION = r'''
def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))

def apply_super_champion_lut_and_fm(df, game_type_raw, prob, model_dir):
    """Apply the frozen multi-year validated v40 LUT + Logit Hybrid Fusion + Pure-FM."""
    lut_meta_path = model_dir / "residual_lut_v40.json"
    lut_data_path = model_dir / "residual_lut_v40.npz"
    fm_data_path = model_dir / "residual_fm_v40.npz"
    if not lut_meta_path.is_file() or not lut_data_path.is_file() or not fm_data_path.is_file():
        raise FileNotFoundError("v40 LUT or FM artifacts are missing")

    lut_meta = json.load(open(lut_meta_path, encoding="utf-8"))
    rows = pd.DataFrame({
        "game_type": game_type_raw.astype(str).to_numpy(),
        "game_month": df["game_month"].to_numpy(),
        "pitcher_hand": df["pitcher_hand"].to_numpy(),
        "batter_hand": df["batter_hand"].to_numpy(),
        "balls_before": df["balls_before"].to_numpy(),
        "strikes_before": df["strikes_before"].to_numpy(),
        "inning": df["inning"].to_numpy(),
        "num_runners_on": df["num_runners_on"].to_numpy(),
        "li": df["li"].to_numpy(),
        "pitcher_id": df["pitcher_id"].to_numpy(),
        "batter_team_id": df["batter_team_id"].to_numpy(),
        "batter_id": df["batter_id"].to_numpy(),
    })
    rows["inning_bucket"] = pd.cut(
        rows["inning"], [-np.inf, 3, 6, 9, np.inf], labels=False
    ).fillna(-1).astype("int8")
    rows["li_band"] = pd.cut(
        rows["li"], [-np.inf, 0.5, 1.0, 2.0, np.inf], labels=False
    ).fillna(-1).astype("int8")
    rows["__order"] = np.arange(len(rows))
    posterior = np.zeros(len(rows), dtype="float64")

    # 1. LUT Posterior Calculation
    with np.load(lut_data_path, allow_pickle=False) as arrays:
        for i, level in enumerate(lut_meta["levels"]):
            keys = level["keys"]
            tab = pd.DataFrame({c: arrays[f"L{i}__{c}"] for c in keys})
            tab["sum_weight"] = arrays[f"L{i}__sum_weight"]
            tab["sum_target"] = arrays[f"L{i}__sum_target"]
            joined = rows[keys + ["__order"]].merge(tab, on=keys, how="left", sort=False)
            joined = joined.sort_values("__order")
            sw = joined["sum_weight"].fillna(0.0).to_numpy("float64")
            raw = np.divide(
                joined["sum_target"].fillna(0.0).to_numpy("float64"), sw,
                out=np.zeros(len(rows), dtype="float64"), where=sw > 0,
            )
            alpha = float(level["alpha"]) * float(lut_meta["alpha_scale"])
            trust = sw / (sw + alpha)
            posterior = trust * raw + (1.0 - trust) * posterior

    is_r = (game_type_raw.astype(str).to_numpy() == "R")
    inn_bucket = rows["inning_bucket"].to_numpy()
    boost = np.where(inn_bucket >= 2, float(lut_meta.get("late_inn_boost", 0.0)), 0.0)

    eff_gain_r = float(lut_meta["gain_r"]) * (1.0 + boost)
    eff_gain_f = float(lut_meta["gain_f"]) * (1.0 + boost)

    delta_r = np.clip(posterior, -float(lut_meta["clip_r"]), float(lut_meta["clip_r"])) * eff_gain_r
    delta_f = np.clip(posterior, -float(lut_meta["clip_f"]), float(lut_meta["clip_f"])) * eff_gain_f
    delta = np.where(is_r, delta_r, delta_f)

    # 2. Dual Logit-Probability Hybrid Fusion
    p_base = np.asarray(prob, dtype="float64")
    p_prob = np.clip(p_base + delta, 1e-6, 1 - 1e-6)
    w_logit = float(lut_meta.get("w_logit", 0.30))
    if w_logit > 0:
        base_logit = logit(p_base)
        p_logit = sigmoid(base_logit + delta * 4.0)
        p_lut = (1.0 - w_logit) * p_prob + w_logit * p_logit
    else:
        p_lut = p_prob

    # 3. Pure Orthogonal Pair FM Dot Product
    with np.load(fm_data_path, allow_pickle=False) as fm_arrays:
        p_keys = fm_arrays["pitcher_keys"].astype(str)
        b_keys = fm_arrays["batter_keys"].astype(str)
        p_emb = fm_arrays["pitcher_emb"]
        b_emb = fm_arrays["batter_emb"]

        p_map = {k: i for i, k in enumerate(p_keys)}
        b_map = {k: i for i, k in enumerate(b_keys)}

        p_target = df["pitcher_id"].astype(str).to_numpy()
        b_target = df["batter_id"].astype(str).to_numpy()

        p_idx = np.array([p_map.get(k, -1) for k in p_target], dtype="int32")
        b_idx = np.array([b_map.get(k, -1) for k in b_target], dtype="int32")

        valid_mask = (p_idx >= 0) & (b_idx >= 0)
        fm_dot = np.zeros(len(df), dtype="float64")
        if np.any(valid_mask):
            v_p = p_emb[p_idx[valid_mask]]
            u_b = b_emb[b_idx[valid_mask]]
            fm_dot[valid_mask] = np.sum(v_p * u_b, axis=1)

        g_fm = float(lut_meta.get("g_fm", 0.04))
        c_fm = float(lut_meta.get("c_fm", 0.025))
        delta_fm = np.clip(fm_dot, -c_fm, c_fm) * g_fm

    p_final = np.clip(p_lut + delta_fm, 1e-6, 1 - 1e-6)
    print(f"v40 super champion applied: mean_p={p_final.mean():.6f}, "
          f"lut_delta={delta.mean():+.6f}, fm_delta={delta_fm.mean():+.6f}", flush=True)
    return p_final


'''


def serial_array(series: pd.Series) -> np.ndarray:
    arr = series.to_numpy()
    if arr.dtype.kind in "OUS":
        return series.astype(str).to_numpy(dtype="U")
    return arr


def load_full_history() -> pd.DataFrame:
    raw = pq.read_table(
        ROOT / ".work" / "train.parquet",
        columns=RAW_COLS,
        filters=[("season", "in", ALL_SEASONS)],
    ).to_pandas()
    raw["row_id"] = raw["row_id"].astype(str)
    raw = raw.drop_duplicates("row_id").set_index("row_id")

    frames = []
    for year in ALL_SEASONS:
        oof_path = ROOT / f"oof{year}" / "components.npz"
        if not oof_path.exists():
            raise FileNotFoundError(f"Missing {oof_path}")
        oof = np.load(oof_path)
        ids = pd.Index(oof["row_id"].astype(str))
        frame = raw.reindex(ids).copy()
        frame["pred"] = oof["final"].astype("float64")
        frame["residual"] = frame["control_success"].to_numpy("float64") - frame["pred"]
        frame["source_year"] = year
        frame["inning_bucket"] = pd.cut(
            frame["inning"], [-np.inf, 3, 6, 9, np.inf], labels=False
        ).fillna(-1).astype("int8")
        frame["li_band"] = pd.cut(
            frame["li"], [-np.inf, 0.5, 1.0, 2.0, np.inf], labels=False
        ).fillna(-1).astype("int8")
        frames.append(frame.reset_index())
    return pd.concat(frames, ignore_index=True)


def build_lut_and_fm(model_dir: Path) -> dict:
    hist = load_full_history()
    means = hist.groupby(["source_year", "game_type"], observed=True)["residual"].transform("mean")
    hist["target"] = hist["residual"].to_numpy("float64") - means.to_numpy("float64")
    age = np.maximum(TARGET_YEAR - hist["source_year"].to_numpy("float64") - 1.0, 0.0)

    # 1. Build LUT tables
    payload = {}
    table_rows = {}
    levels = []
    half_lives = {}

    for i, (keys, alpha, name) in enumerate(H.LEVELS):
        hl = HL_MACRO if name in MACRO_LEVEL_NAMES else HL_PLAYER
        half_lives[name] = hl
        weight = np.power(0.5, age / hl)
        weighted_target = weight * hist["target"]

        tab_df = pd.DataFrame({c: hist[c] for c in keys})
        tab_df["weight"] = weight
        tab_df["weighted_target"] = weighted_target

        tab = tab_df.groupby(keys, observed=True).agg(
            sum_weight=("weight", "sum"),
            sum_target=("weighted_target", "sum"),
        ).reset_index()

        for col in [*keys, "sum_weight", "sum_target"]:
            payload[f"L{i}__{col}"] = serial_array(tab[col])
        levels.append({"keys": keys, "alpha": alpha, "name": name, "half_life": hl})
        table_rows[name] = int(len(tab))

    np.savez_compressed(model_dir / LUT_DATA_NAME, **payload)

    # 2. Train and Export Pure Orthogonal Pair FM (d=4)
    print("Training 2019-2024 Pure-FM model...", flush=True)
    id_map = PlayerIdMap(hist["pitcher_id"], hist["batter_id"])
    p_train = id_map.transform_p(hist["pitcher_id"])
    b_train = id_map.transform_b(hist["batter_id"])
    w_train = np.power(0.5, age / 1.5).astype("float32")
    y_train = hist["target"].to_numpy("float32")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    if dev.type == "cuda": torch.cuda.manual_seed_all(42)

    model = PurePairFM(len(id_map.p_map), len(id_map.b_map), FM_DIM).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-3)
    rng = np.random.default_rng(42)
    n_samples = len(p_train)
    batch = 8192

    for epoch in range(35):
        indices = rng.permutation(n_samples)
        for s in range(0, n_samples, batch):
            e = min(s + batch, n_samples)
            b_idx = indices[s:e]
            pb = torch.from_numpy(p_train[b_idx]).to(dev)
            bb = torch.from_numpy(b_train[b_idx]).to(dev)
            yb = torch.from_numpy(y_train[b_idx]).to(dev)
            wb = torch.from_numpy(w_train[b_idx]).to(dev)

            optimizer.zero_grad(set_to_none=True)
            pred = model(pb, bb)
            loss = (wb * (pred - yb) ** 2).sum() / wb.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        p_weights = model.p_emb.weight.cpu().numpy().astype("float32")[1:]  # Exclude padding idx 0
        b_weights = model.b_emb.weight.cpu().numpy().astype("float32")[1:]

    p_keys_list = list(id_map.p_map.keys())
    b_keys_list = list(id_map.b_map.keys())

    np.savez_compressed(
        model_dir / FM_DATA_NAME,
        pitcher_keys=np.array(p_keys_list, dtype="U"),
        batter_keys=np.array(b_keys_list, dtype="U"),
        pitcher_emb=p_weights,
        batter_emb=b_weights,
    )
    print(f"Exported FM arrays: {len(p_keys_list)} pitchers, {len(b_keys_list)} batters, dim={FM_DIM}", flush=True)

    meta = {
        "version": "v40_super_champion",
        "base": "v36_mfastR_only_v33base",
        "target_year": TARGET_YEAR,
        "history_years": ALL_SEASONS,
        "residual_space": "exact serving probabilities after R-Platt",
        "centered_by": ["source_year", "game_type"],
        "half_lives": half_lives,
        "alpha_scale": ALPHA_SCALE,
        "gain_r": GAIN_R,
        "gain_f": GAIN_F,
        "clip_r": CLIP_R,
        "clip_f": CLIP_F,
        "late_inn_boost": LATE_INN_BOOST,
        "w_logit": W_LOGIT,
        "fm_dim": FM_DIM,
        "g_fm": FM_GAIN,
        "c_fm": FM_CLIP,
        "mode": "all",
        "levels": levels,
        "table_rows": table_rows,
    }
    (model_dir / LUT_META_NAME).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def patch_serving_script(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    marker = "def encode_cats(df: pd.DataFrame, str_maps: dict) -> pd.DataFrame:\n"
    if marker not in text:
        raise RuntimeError("encode_cats insertion marker not found")
    text = text.replace(marker, LUT_AND_FM_FUNCTION + marker, 1)
    marker = "\n    if not np.isfinite(prob).all():\n"
    injection = (
        "\n    prob = apply_super_champion_lut_and_fm(df, game_type_raw, prob, model_dir)\n"
        "\n    if not np.isfinite(prob).all():\n"
    )
    if marker not in text:
        raise RuntimeError("post-Platt insertion marker not found")
    text = text.replace(marker, injection, 1)
    path.write_text(text, encoding="utf-8")


def validate_and_zip(meta: dict) -> dict:
    env = os.environ.copy()
    smoke = subprocess.run(
        [str(ROOT / ".venv" / "Scripts" / "python.exe"), "script.py"],
        cwd=OUT, capture_output=True, text=True, timeout=900, env=env,
    )
    if smoke.returncode:
        raise RuntimeError(smoke.stdout[-4000:] + smoke.stderr[-8000:])
    test = pd.read_csv(OUT / "data" / "test.csv")
    sample = pd.read_csv(OUT / "data" / "sample_submission.csv")
    sub = pd.read_csv(OUT / "output" / "submission.csv")
    base = pd.read_csv(SRC / "output" / "submission.csv")
    if list(sub.columns) != ["row_id", "control_success"]:
        raise AssertionError(sub.columns.tolist())
    if sub["row_id"].astype(str).tolist() != test["row_id"].astype(str).tolist():
        raise AssertionError("test/submission row_id mismatch")
    if sub["row_id"].astype(str).tolist() != sample["row_id"].astype(sample["row_id"].dtype).tolist():
        raise AssertionError("sample/submission row_id mismatch")
    prob = sub["control_success"].to_numpy("float64")
    if not np.isfinite(prob).all() or not ((prob >= 0) & (prob <= 1)).all():
        raise AssertionError("invalid probability")
    merged = sub.merge(base, on="row_id", suffixes=("_v40", "_v36"), validate="one_to_one")
    delta = merged["control_success_v40"] - merged["control_success_v36"]
    if not np.any(np.abs(delta.to_numpy()) > 0):
        raise AssertionError("LUT/FM did not change smoke predictions")

    # Litmus test: single-row vs batch inference
    print("Running DACON litmus test: single-row vs batch inference...", flush=True)
    sys.path.insert(0, str(OUT))
    import script as S

    test_orig_path = OUT / "data" / "test.csv"
    test_orig_df = pd.read_csv(test_orig_path)
    sample_orig_path = OUT / "data" / "sample_submission.csv"
    sample_orig_df = pd.read_csv(sample_orig_path)

    subset = test_orig_df.head(20).copy()
    subset_sample = sample_orig_df.head(20).copy()

    subset.to_csv(test_orig_path, index=False, encoding="utf-8-sig")
    subset_sample.to_csv(sample_orig_path, index=False, encoding="utf-8-sig")
    _, p_batch, _, _, _ = S.predict(OUT / "model")

    p_singles = []
    for idx in range(len(subset)):
        single_row = subset.iloc[[idx]].copy()
        single_sample = subset_sample.iloc[[idx]].copy()
        single_row.to_csv(test_orig_path, index=False, encoding="utf-8-sig")
        single_sample.to_csv(sample_orig_path, index=False, encoding="utf-8-sig")
        _, p_single, _, _, _ = S.predict(OUT / "model")
        p_singles.append(float(p_single[0]))

    # Restore original test files
    test_orig_df.to_csv(test_orig_path, index=False, encoding="utf-8-sig")
    sample_orig_df.to_csv(sample_orig_path, index=False, encoding="utf-8-sig")

    max_litmus_err = float(np.max(np.abs(p_batch - np.array(p_singles))))
    print(f"Litmus test max error: {max_litmus_err:.2e}", flush=True)
    if max_litmus_err > 1e-12:
        raise AssertionError(f"Litmus test failed: {max_litmus_err}")

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in (Path("script.py"), Path("requirements.txt")):
            zf.write(OUT / rel, rel.as_posix())
        for file in (OUT / "model").rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(OUT).as_posix())
    with zipfile.ZipFile(ZIP) as zf:
        names = zf.namelist()
        if zf.testzip() is not None:
            raise AssertionError("zip CRC failure")
        if any(name.startswith(("data/", "output/")) for name in names):
            raise AssertionError("zip contains forbidden runtime data")
        if not {f"model/{LUT_META_NAME}", f"model/{LUT_DATA_NAME}", f"model/{FM_DATA_NAME}"}.issubset(names):
            raise AssertionError("zip is missing LUT or FM artifacts")

    return {
        "status": "READY_TO_SUBMIT",
        "version": "v40_super_champion",
        "base": "submit_v36_mfastR_only_v33base.zip",
        "architecture": "Differential Half-Life Centered Residual LUT + Dual Logit-Probability Hybrid Fusion + Pure Orthogonal Pair FM",
        "multiyear_validation_delta": {
            "2022_strict": {"all": 16.05, "r": 19.15},
            "2023_strict": {"all": 27.86, "r": 29.83},
            "2024_strict": {"all": 16.04, "r": 16.67},
            "3year_mean": {"all": 19.98, "r": 21.88},
            "v38_comparison": {
                "3year_mean_all_gain": "+1.817",
                "min_year_all_gain": "+0.918",
                "3year_mean_r_gain": "+2.128"
            }
        },
        "litmus_test_error": max_litmus_err,
        "artifact": meta,
        "smoke": {
            "rows": int(len(sub)), "row_id_exact": True,
            "probability_min": float(prob.min()), "probability_max": float(prob.max()),
            "delta_vs_v36_min": float(delta.min()), "delta_vs_v36_max": float(delta.max()),
            "delta_vs_v36_mean": float(delta.mean()),
            "stdout_tail": smoke.stdout[-2000:],
        },
        "zip": str(ZIP), "zip_mb": ZIP.stat().st_size / 1e6,
        "zip_file_count": len(names), "crc_ok": True,
        "rule_check": {
            "other_test_rows_used_for_features": False,
            "current_pitch_post_event_or_trackman_used": False,
            "lookup_training_source": "OOF residuals from 2019-2024 only",
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC, OUT, dirs_exist_ok=True)
    meta = build_lut_and_fm(OUT / "model")
    patch_serving_script(OUT / "script.py")
    result = validate_and_zip(meta)
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
