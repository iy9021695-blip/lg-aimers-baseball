# 포트폴리오 근거 원장

## 증거 등급

| 등급 | 정의 | 포트폴리오에서의 표현 |
|---|---|---|
| 공식 | 대회 채점 서버 결과 | 성공/실패 확정 |
| 동결 로컬 | 선택 연도와 확인 연도를 분리한 OOF | 가능성 또는 기각 |
| 다연도 로컬 | 3개 이상 연도에서 같은 조건·방향 | 유력하지만 비공식 |
| 탐색 | 선택 연도·단일 시드·단일 면 | 가설 생성용 |
| 진단 | 성능 채택이 목적이 아닌 분석 | 모델링 지식 |
| 미확인 | 문서 충돌 또는 최종 평가 없음 | 결론 보류 |

서로 다른 기준면의 BSS 절대값은 비교하지 않는다. 같은 행·기준 모델·평가식에서 계산한 증분만 비교한다.

## 전체 범위

- `LG_BASEBALL/analysis/leaderboard_history.csv`: 공식 제출 119건 전량, 점수·실패·시각.
- `LG_Aimers_baseball/.../hypothesis_experiment_catalog.csv`: 문서에서 복원한 가설 396건 전량.
- 396건의 원장 상태: rejected 149, other 111, unresolved 99, positive_or_diagnostic 32, adopted_or_deployed 5.
- 원장 상태는 당시 문구를 정규화한 것이며, 이후 공식 실패가 확인된 `v30` 같은 항목도 있어 최종 판정으로 그대로 사용하지 않았다.
- `EXPERIMENT_LEDGER.csv`: 공식·동결·사후 실험 중 포트폴리오 서사에 직접 쓰인 대표 47건을 후행 증거로 재판정한 표.

## 1차 소스

| 주제 | 파일 | 사용한 근거 |
|---|---|---|
| 공식 성과 곡선 | `analysis/leaderboard_history.csv` | 119 제출, 104 채점, 최종 1147.22 |
| 대회 후반 운영 | `SESSION_SUMMARY.md` | v49~최종, 공식/로컬 전이율, ETA 충돌 |
| 본류 실험 | `EXPERIMENT_LOG.md` | 버전별 가설·결과·판정 |
| 전체 프로젝트 계보 | `LG_Aimers_baseball/.../01_MASTER_PROJECT_SUMMARY.md` | v1~v32, CatNN, 주요 실패 |
| 실패 상세 | `LG_Aimers_baseball/.../06_FAILURE_REGISTRY.md` | 정적 피처·상호작용·구간 분리 실패 |
| 초기 아키텍처 | `LG_Aimers_baseball/.../05_MODEL_ARCHITECTURE.md` | CatBoost/LGBM/HGB 구성과 상관 교훈 |
| 검증 규칙 | `LG_Aimers_baseball/.../04_EXPERIMENT_PROTOCOL.md` | walk-forward, 시드, 음성 대조군 |
| 데이터·문서 충돌 | `LG_Aimers_baseball/.../10_SOURCE_CONFLICTS.md` | 피처수·BSS면·TrackMan 한계 |
| 전체 가설 원장 | `LG_Aimers_baseball/.../tables/hypothesis_experiment_catalog.csv` | 396개 가설과 출처 행 |
| 사후 드리프트 진단 | `analysis/v55_wp40/year_generalization_diagnostic/diagnostic_results.json` | 연도·클래스·구성비/그룹내 분해 |

## 핵심 수치 재계산

- 공식 점수 상승: `1147.2239131192 − 549.5119345223 = 597.7119785969`.
- 첫 25시간 상승: `1033.1295687378 − 549.5119345223 = 483.6176342155`.
- 비중: `483.6176 / 597.7120 = 80.91%`.
- 채점 실패율: `15 / 119 = 12.61%`.
- 기준 제출을 제외한 신기록: 26건. 그중 +4.4 초과 11건.
- 팀 별도 라인: 17건, 채점 15건, 실패 2건, 최고 1094.80, 당대 본류 최고 갱신 0건.

재계산 코드는 `analysis/retrospective_stats.py`에 있다.

## 드리프트에 대한 확인·추론·미확인

### 확인

- 2023→2024 성공률 −1.346%p, middle failure +2.295%p.
- 월 구성비 효과 −0.047%p, 월 내부 변화 −1.299%p.
- 투수 손 구성비 효과 −0.028%p, 손 내부 변화 −1.318%p.
- 다음 해와 가장 가까운 이전 기간은 전환마다 달랐다.
- 투수 상대 순위는 타자보다 안정적이었다.
- 시즌 누적률은 평가 행 간 참조 없이 거의 모든 행에서 복원 가능했다.

### 근거 있는 추론

- 2024 하락은 단순한 표본 구성 변화보다 리그 전체 수준 이동에 가깝다.
- raw season rate보다 shrunk pitcher relative effect + adaptive year intercept가 더 타당한 모형이다.
- 2023 단일 연도에서 고른 절대 비율 보정은 2024의 다른 절편 방향 때문에 실패했다.

### 미확인

- 2024 middle failure 증가의 원인이 라벨 규칙·센서·코칭·구종 구성 중 무엇인지는 확인되지 않았다.
- 공식 η와 OOF η의 부호 충돌 원인은 계보와 평가면을 재현하기 전까지 확정할 수 없다.
- Public/Private 구분과 최종 순위는 저장소에서 확인되지 않았다.

## 재현성 주의사항

- 일부 오래된 문서는 production 피처 수를 111개와 138개로 다르게 기록한다.
- 초기 문서의 +116 BSS 같은 수치는 후반 운영 면과 직접 비교할 수 없다.
- TrackMan 현재 투구 피처의 성능은 배포 불가능한 상한선일 뿐이다.
- 공식 제출 계보는 저장소 git이 아니라 리더보드 CSV를 기준으로 했다.
