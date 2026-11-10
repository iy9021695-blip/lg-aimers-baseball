# LG Aimers 전체 프로젝트 종합 정리

## 1. 문제와 평가 원칙

목표는 현재 투구 직전 정보로 `control_success`의 확률을 예측하는 것이다. 로컬 비교는
주로 Brier skill score 계열 점수를 사용했고, 실제 제출 점수와 로컬 점수의 절대값은
직접 환산하지 않는다. 과거 4개 공식 앵커로 로컬→공식 매핑을 시도했을 때 Ridge MAE가
108점, Spearman이 0.536에 그쳐 점 추정을 신뢰할 수 없었다.

모든 최종 피처는 현재 행과 과거 학습 산출물만 사용해야 한다. 평가 배치 전체의 중앙값,
분포, 순서, 다른 행을 사용해서는 안 된다. 이 원칙 때문에 CatBoost+NN v1에서 test
중앙값으로 NN 결측을 채우던 코드는 v2에서 저장된 train 중앙값으로 수정됐다.

## 2. 2026-08-17 현재 모델 상태

| 버전 | 핵심 변경 | 내부 근거 | 실제 상태 |
|---|---|---|---|
| v1 | 초기 앙상블 + Platt | 복구 기준선 | 공식 약 1010.55 |
| NextGen ratio70 | 실패원인 전문가와 최근창 등 | 로컬 826.99 | 공식 약 1026 |
| V6 HCP | 자체 계보 강한 기준선 | 2024 OOT 838.01 | 공식 약 1033 |
| v28 | 7개 멤버, exp_ctrl/pn 12피처, m065/m080 제외, R-only Platt | 2024를 보며 개발돼 낙관 편향 주의 | **1085.10** |
| v29 | v28 + R Platt/Beta 평균 refinement | honest 2-fold +1.21 | 1080.17, 기각 |
| v30 | v28 + m105 좌/우완 완전분리 | 2023 +12.91, 2024 +0.74 | 1084.78, 기각 |
| v31a | m105 trial12+isotonic + HGB trial6 | 2023/24 양수, 2022 HGB 붕괴 | 1084.45, 기각 |
| v31b | v31a에서 m065/m080 제외판 | ZIP 존재 | 제출 여부 불명확 |
| **v32** | v28에서 m105만 trial12 + reverse-rate isotonic 2피처로 교체 | 2022/23/24 R relative +1.90/+0.63/+1.22 | **1086.00, 현재 최고** |
| v33 | v32 + HGB trial14로 보이는 ZIP | 결과 문서 없음 | artifact-only, 미확정 |
| CatBoost+NN v2 | 동일 329피처 CatBoost+NN, train median 컴플라이언스 수정 | 기본 819.04, 채택분 적용 시 약 835 추정 | 미제출, 공식 앵커 없음 |

현재 배포 기준은 v32다. v28은 v32의 베이스이고 v29~v31은 실전에서 v28을 넘지
못했다. v33은 실행 파일이 있다는 사실만 확인됐으므로 결과가 아니다.

## 3. v28/v29/v32 구성

세 패키지는 공통적으로 다음 7개 예측 멤버를 조합한다.

| 멤버 | 피처 수 v28/v29 | 피처 수 v32 | 역할 |
|---|---:|---:|---|
| `m105` CatBoost | 115 | **117** | 주력 멤버. v32에서 isotonic 2피처 추가 |
| `mfast` CatBoost | 103 | 103 | 빠른/다른 규제 축 |
| `mexp` CatBoost | 111 | 111 | 확장 피처 축 |
| `lgbm` | 84 | 84 | 알고리즘 다양성 |
| `hgb` | 84 | 84 | 히스토그램 부스팅 |
| `hgb63` | 84 | 84 | 좁은 세그먼트 패치 |
| `depth7` | 103 | 103 | 다른 깊이의 CatBoost 패치 |

각 멤버는 같은 피처를 쓰지 않는다. 정확한 포함 여부는
`tables/model_feature_membership_wide.csv`, 원본 순서는 각
`source_exact/v*/model/*_feats.json`에서 확인한다.

v28의 핵심 후처리는 확률 offset, `game_type`별 offset, R 세그먼트 전용 Platt다.
R-Platt 상수는 `T=0.9034`, `b=0.00695`로 기록돼 있다. v29는 이 위에 Beta 계열을
평균해 작은 honest CV 이득을 얻었지만 리더보드에서 -4.93이었다. v32는 v28의
후처리와 가중치를 유지하고 m105만 교체했다.

v32의 두 신규 피처는 `p_ins_reverse_iso`,
`asof_pitcher_reverse_rate_iso`다. R+F 학습 데이터로
`IsotonicRegression(increasing=False)`을 fit해 reverse-rate와 성공확률의 단조 관계를
변환한다. 모델 재조정과 달리 자유도가 낮고 3개 독립연도에서 방향이 일치했다.

## 4. CatBoost+NN 구성

CatBoost와 NN은 **서로 다른 피처가 아니라 동일한 329개 피처**를 사용한다.

- CatBoost: 329개 전체, 범주형은 문자열 결측 토큰 처리
- NN: 범주형 12개 embedding + 수치형 317개
- NN 미지 범주: vocabulary OOV index 0
- NN 수치 결측: v2의 저장된 train median → 저장된 scaler
- 최종: `blend_u * NN + (1-blend_u) * CatBoost`, 현 설정 `u=0.47`
- 후처리: 범위 clipping만 있고 Platt/isotonic/prior shift 없음

329개는 기존 확립 파이프라인 222개 결과에 `tm_velo_spin_decoupling`과 나머지
107개를 합친 뒤 `simple_feature_cols.json` 순서로 선택한다. 실제 구현은
`source_exact/catnn_v2/script.py`, `build_features_full.py`,
`remaining_features.py`가 진실 원본이다.

CatBoost+NN 개선 실험에서 로컬 확인까지 통과한 것은 두 가지다.

| 변경 | 2024 확인 | 상태 |
|---|---:|---|
| 시드배깅 | +8.46 | 채택 권고, 12/12 폴드-변형 양수 |
| F1 3클래스 CatBoost 추가멤버, 부분혼합 w=0.5 | +7.55 | 채택, 5시드 중 4개 양수 |

그러나 이 둘을 반영한 최종 제출 패키지는 아직 완성·제출되지 않았다. 기본
CatBoost+NN도 공식 점수가 없으므로 로컬 약 +16을 공식 개선으로 표현하면 안 된다.

## 5. 피처 자산의 구조

329개 피처는 27개 계열이다. 큰 블록은 다음과 같다.

- 원본 상황/ID/as-of: 59개
- history smoothing/recent/matchup/team/regime: 126개 안팎
- TrackMan profile·구종·상황·workload·trend·unsupervised: 82개 안팎
- 능력×상황 및 상황×상황 상호작용: 47개
- strict prior-season 조건부 as-of: 15개

정확한 계열별 수량과 계산법은 `tables/feature_family_catalog.csv`, 개별 컬럼은
`tables/feature_catalog_329.csv`에 있다. 329개 중 기존 계보에서 온 것이 180개,
새 피처 또는 원본 직접 사용이 149개다.

등급 원장을 합치면 S 44개, A 44개, B 92개, C 107개이며 42개 원본/신규 피처는
등급이 비어 있다. 등급은 중요도·커버리지·연도 부호·중복도를 사용한 연구용 판단이고,
단독 제거를 보증하지 않는다. 실제 피처 제거 실험에서 SCREEN45, REWORK10,
KEEP_TEST27 제거는 모두 음수였고, v28의 115피처 블록 감사도 제거 가능한 블록을
찾지 못했다.

## 6. 가장 강한 데이터 관찰

### train

- 1,475,092행, 49열, 2019~2024.
- 투수와 타자의 `asof_n`은 원본 행 순서에서 각각 정확히 1씩 증가한다.
- 복원 가능한 1,474,300행에서 누적 성공수 차분이 `control_success`와 100% 일치한다.
- F리그의 반복 투수 기준 2022→2023 success -22.13%p, reverse +24.58%p다.
- 2020 F middle 증가, 2021~22 reverse↔middle 이동도 있어 F는 단일 레짐이 아니다.

### TrackMan

- 1,793,078행, 30열, 2019~2024.
- 2022 경계에 날짜 형식, 자동 구종 이름/분류, extension 레벨이 동시에 바뀐다.
- `pitch_type_group`은 사실상 자동 구종 대분류이며 2022 변경 영향을 받는다.
- 수동 `tagged_pitch_type`을 직접 3그룹화하면 train 구종비와의 투수별 L1 평균이
  0.1561에서 0.0849로 감소한다.
- 2024에는 동일 투수·동일 수동구종의 IVB가 공통 하락하는 별도 이동이 보인다.
- 매핑 충돌은 없지만 `tm_matched`는 물리 정보와 함께 베테랑/경력 프록시다.
- 전체 `tm_*_std`는 구종 내 반복성, 구종 간 차이, 센서 극단값을 함께 담는다.

이 중 수치 변화는 관찰이다. 계측 파이프라인 또는 라벨 판정 규칙이 바뀌었다는 설명은
강한 원인 가설이며 외부 메타데이터로 최종 확정된 사실은 아니다.

## 7. 채택된 핵심 결과

- v32 m105 trial12 + reverse-rate isotonic: 3개 연도 R relative 양수, 실제 +0.90.
- v28 R-only Platt: 해당 계보에서 채택돼 실제 고득점 구조의 일부가 됨.
- CatBoost+NN 시드배깅: 2024 확인 +8.46.
- CatBoost+NN F1 3클래스 추가멤버 w=0.5: 2024 확인 +7.55.
- 최근 성공률 0.5/0.3/0.2 결합, strict prior-season 조건부 as-of, 다양한 TrackMan
  프로필은 최종 329 입력에 포함되어 있다.
- 규칙 4 수정: test median 대치를 제거하고 train median을 저장·사용.

F1 보조 라벨은 투수 누적 `n × rate`의 다음 행 차분으로 학습 행에서만 복원한다.
`class0=success`, `class1=failure & (reverse or middle)`, `class2=other failure`다.
복원 success 일치율은 99.89% 범위에서 1.0이고,
`P(success | reverse or middle)=0`이 확인됐다. 추론 입력에는 보조 정답을 넣지 않는다.

## 8. 반복해서 기각된 방향

- 연도 하나에서 적합한 Platt/Beta/캡 보정과 prior shift
- F/R 완전 분리, 무차별 최근연도 가중, last-season 전문가
- NN 결측 지시자, epochs 6/12/early stopping; 현재 3 epochs가 최선
- pitcher one-hot, ID 제거, random subspace, RMSE 멤버
- TabM, 자체 XGBoost 추가멤버, LightGBM 추가 다양성
- 피처 블록 제거와 구조축 대규모 교체
- 좁은 세그먼트별 개별 멤버 보정
- TrackMan의 여러 직접/재구성/생성형 변형은 대부분 노이즈 또는 연도 부호 불일치

대표적인 과적합 신호는 다음과 같다.

| 방향 | 선택/오라클 이득 | 정직 전이 결과 |
|---|---:|---:|
| Platt 후보정 | 2024 +80.71 | -215.64 |
| prior shift | 2024 +73.71 | 2021 -350.22 |
| 자체 XGB 멤버 | 2024 +55.93 | 2022→2023 -697.92 |
| TabM | 선택 3폴드 +64.36 | 2024 5시드 -67.72 |
| v13식 cap ±0.005 | 2021 +42, 2022 +16 | 2023 -79.75 |

핵심 패턴은 최근 레짐에 맞추는 자유도 큰 조정이 2023 같은 변동에서 무너졌다는
것이다. 후보정 자체가 금지되거나 항상 나쁜 것이 아니라, 적합 연도에서 본 이득을 같은
연도로 평가한 것이 문제다.

## 9. 확립된 검증 규칙

1. 후보정·블렌드 가중치는 적합에 쓰지 않은 다음 연도로 전이해 평가한다.
2. 두 모델의 학습 구간과 피처 생성 조건을 맞춘다.
3. 단일 시드로 채택하지 않는다. paired seed 차이를 본다.
4. 2023은 스트레스 시즌으로 반드시 포함하되 유일한 최적화 목표로 삼지 않는다.
5. 개별 모델 점수만 보지 말고 기존 최종 예측에 추가했을 때의 증분을 본다.
6. 자유도 큰 변경은 2022/2023/2024 최소 3개 독립연도에서 확인한다.
7. 캐시 baseline이 아니라 같은 조건으로 다시 학습한 control 대비 상대 델타를 쓴다.
8. 통과 후보만 untouched 2024 확인에 한 번 올린다.
9. 서브샘플 smoke는 실행 확인용이며 판정에 쓰지 않는다.
10. 제거 실험에도 같은 크기의 random-removal 대조군을 둔다.

## 10. 미완료·미확정

- `asof_fix_v1_summary.csv`: 예정 75행 중 72행, 로그도 중간 종료. 결론 금지.
- `ctr_v1_summary.csv`: 예정 60행 중 36행에서 조기 종료. 승격 산술 불가능으로 기각.
- G2 pitch 6-class 보조모델, G4 ball/strike multi-task: 미실행.
- CatBoost+NN 채택 2건을 모두 넣은 최종 패키지: 미완료·미제출.
- v31b 제출 여부: 불명확.
- v33 HGB trial14: ZIP만 존재, 결과·제출 기록 없음.
- 합동 데이터 감사의 수동 태그 그룹 재구축, 시즌×손×구종 robust z 등은 데이터 근거가
  강한 새 가설이지만 현재 원장상 독립 3연도 full validation 완료를 확인하지 못했다.

## 11. 결론

현재 확정된 최선은 v32다. 프로젝트에서 가장 재현성 있게 살아남은 개선은 기존 강한
모델을 유지하면서 낮은 자유도의 안정적 피처를 추가하거나, 독립 멤버를 부분 평균해
분산을 줄인 경우였다. 반대로 최근 한 시즌에 맞춘 보정, 대규모 구조 교체, 세그먼트
최적화는 로컬 이득이 커 보여도 전이에서 반복해서 무너졌다.

팀원이 새 실험을 시작할 때는 `hypothesis_experiment_catalog.csv`에서 유사 실험을 먼저
검색하고, `feature_catalog_329.csv`에서 이미 존재하는 컬럼과 정의 버전을 확인한 뒤,
동일조건 control + 3개 연도 + paired seeds로 검증하는 것이 가장 중요하다.

