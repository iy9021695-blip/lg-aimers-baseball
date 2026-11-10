"""Quantify the submission history so the retrospective rests on numbers, not memory."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE / "leaderboard_history.csv"


def main() -> None:
    d = pd.read_csv(CSV)
    d["submitted_at"] = pd.to_datetime(d["submitted_at"])
    d = d.sort_values("submitted_at").reset_index(drop=True)
    d["day"] = d["submitted_at"].dt.date

    scored = d.loc[d["score"].notna()].copy()
    failed = d.loc[d["score"].isna()]

    print("=== 규모 ===")
    print(f"총 제출        {len(d)}")
    print(f"채점됨         {len(scored)}")
    print(f"실행 실패      {len(failed)}  ({len(failed)/len(d):.1%})")
    print(f"기간           {d['submitted_at'].min():%Y-%m-%d} ~ {d['submitted_at'].max():%Y-%m-%d}"
          f"  ({(d['submitted_at'].max()-d['submitted_at'].min()).days + 1}일)")
    print(f"일평균         {len(d) / ((d['submitted_at'].max()-d['submitted_at'].min()).days + 1):.1f}건")

    # running best and which submissions actually advanced it
    scored["running_best"] = scored["score"].cummax()
    scored["is_new_best"] = scored["score"] >= scored["running_best"]
    scored["gain"] = scored["running_best"].diff().fillna(scored["score"].iloc[0])
    advances = scored.loc[scored["is_new_best"] & (scored["gain"] > 0)]
    # The first scored submission establishes the baseline; it is not an improvement.
    improvements = advances.iloc[1:].copy()

    print("\n=== 신기록 지점 (베이스라인 포함) ===")
    print(f"{len(advances)} / {len(scored)}  ({len(advances)/len(scored):.1%})")
    print(advances[["submitted_at", "file", "score", "gain"]]
          .assign(submitted_at=lambda x: x["submitted_at"].dt.strftime("%m-%d %H:%M"),
                  score=lambda x: x["score"].round(2), gain=lambda x: x["gain"].round(2))
          .to_string(index=False))

    print("\n=== 신기록 갱신폭 분포 (베이스라인 제외) ===")
    g = improvements["gain"]
    for lo, hi, label in [(0, 1, "+0 ~ +1"), (1, 3, "+1 ~ +3"), (3, 10, "+3 ~ +10"),
                          (10, 1e9, "+10 이상")]:
        sel = g[(g > lo) & (g <= hi)]
        print(f"  {label:10s} {len(sel):3d}건   합계 {sel.sum():8.2f}")
    print(f"  측정한계(±4.4)를 넘는 단일 갱신: {int((g > 4.4).sum())}건")

    print("\n=== 상위 10개 개선이 전체 상승분에서 차지하는 비중 ===")
    total_rise = scored["score"].max() - scored["score"].iloc[0]
    top10 = g.nlargest(10).sum()
    print(f"  전체 상승  {total_rise:.2f}")
    print(f"  상위 10건  {top10:.2f}  ({top10/total_rise:.1%})")
    print(f"  상위 3건   {g.nlargest(3).sum():.2f}  ({g.nlargest(3).sum()/total_rise:.1%})")

    first_at = scored["submitted_at"].iloc[0]
    first_score = scored["score"].iloc[0]
    first_25h = scored.loc[scored["submitted_at"] <= first_at + pd.Timedelta(hours=25), "score"].max()
    first_25h_gain = first_25h - first_score
    print("\n=== 첫 25시간과 이후 ===")
    print(f"  첫 25시간  +{first_25h_gain:.2f}  ({first_25h_gain/total_rise:.1%})")
    print(f"  이후 26일  +{total_rise-first_25h_gain:.2f}")

    print("\n=== 정체 구간 (신기록 없이 흘러간 기간) ===")
    best_days = advances["submitted_at"].tolist()
    prev = d["submitted_at"].min()
    gaps = []
    for t in best_days:
        gaps.append(((t - prev).total_seconds() / 3600, prev, t))
        prev = t
    gaps.append((( d["submitted_at"].max() - prev).total_seconds() / 3600, prev,
                 d["submitted_at"].max()))
    for h, a, b in sorted(gaps, reverse=True)[:5]:
        n = int(((d["submitted_at"] > a) & (d["submitted_at"] <= b)).sum())
        print(f"  {h:6.1f}시간  {a:%m-%d %H:%M} -> {b:%m-%d %H:%M}   그 사이 제출 {n}건")

    print("\n=== 실패 유형 ===")
    for note, n in failed["note"].value_counts().items():
        print(f"  {n}건  {note}")

    # User-confirmed ownership: these prefixes are a teammate's independent line.
    team_mask = d["file"].str.match(r"(?i)(?:Aimers_|NextGen_|OwnModel_)", na=False)
    team = d.loc[team_mask].copy()
    team_scored = team.loc[team["score"].notna()]
    team_best = team_scored.loc[team_scored["score"].idxmax()]
    print("\n=== 팀원 별도 탐색 라인 ===")
    print(f"  제출 {len(team)}건 / 채점 {len(team_scored)}건 / 실행 실패 {team['score'].isna().sum()}건")
    print(f"  최고 {team_best['score']:.2f}  ({team_best['file']})")
    print("  당시 submit_vNN 본류 신기록 갱신 0건")

    print("\n=== 점수 구간별 제출 밀도 (탐색 비용) ===")
    bins = [0, 900, 1000, 1050, 1100, 1130, 1140, 1145, 1200]
    labels = ["~900", "900-1000", "1000-1050", "1050-1100", "1100-1130",
              "1130-1140", "1140-1145", "1145+"]
    scored["band"] = pd.cut(scored["score"], bins=bins, labels=labels)
    print(scored.groupby("band", observed=True).agg(
        제출수=("score", "size"), 최고=("score", "max")).round(2).to_string())

    print("\n=== 챔피언 대비 손실이 큰 제출 (되돌아간 시도) ===")
    champion = scored["score"].max()
    scored["vs_running_best"] = scored["score"] - scored["running_best"]
    worst = scored.nsmallest(10, "vs_running_best")
    print(worst[["submitted_at", "file", "score", "running_best", "vs_running_best"]]
          .assign(submitted_at=lambda x: x["submitted_at"].dt.strftime("%m-%d"),
                  score=lambda x: x["score"].round(1),
                  running_best=lambda x: x["running_best"].round(1),
                  vs_running_best=lambda x: x["vs_running_best"].round(1))
          .to_string(index=False))
    print(f"\n최종 챔피언 {champion:.2f}  (baseline {scored['score'].iloc[0]:.2f} 대비 +{champion - scored['score'].iloc[0]:.2f})")


if __name__ == "__main__":
    main()
