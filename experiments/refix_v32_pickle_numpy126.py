"""v32의 reverse_isotonics.pkl이 로컬 numpy 2.5.2로 피클링됐는데, 서버는 numpy==1.26.4다.
v31a 최초 제출 때 이 정확한 버전 불일치로 ModuleNotFoundError: numpy._core.numeric 크래시가
났던 걸 이미 겪었음 -- 같은 실수 반복하지 않도록 서버와 동일 버전(numpy 1.26.4, sklearn 1.8.0)의
.tmp_serverenv에서 isotonic을 다시 피팅해서 재피클링."""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent.parent
FULL_DATA_DIR = ROOT / ".final"
OUT_DIR = ROOT / ".submission_v32"
REVERSE_COLS = ["p_ins_reverse", "asof_pitcher_reverse_rate"]


def main() -> None:
    print(f"numpy={np.__version__}", flush=True)
    train = pq.read_table(FULL_DATA_DIR / "train_matrix.parquet",
                           columns=REVERSE_COLS + ["control_success"]).to_pandas()
    y = train["control_success"].to_numpy("float64")

    isotonics = {}
    for col in REVERSE_COLS:
        x = train[col].to_numpy("float64")
        ok = ~np.isnan(x)
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
        iso.fit(x[ok], y[ok])
        isotonics[col] = iso
    print(f"isotonics fit: {list(isotonics)}", flush=True)

    out_path = OUT_DIR / "model" / "reverse_isotonics.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(isotonics, f, protocol=4)
    print(f"re-pickled (numpy {np.__version__}, protocol=4) -> {out_path}", flush=True)
    print("[DONE]")


if __name__ == "__main__":
    main()
