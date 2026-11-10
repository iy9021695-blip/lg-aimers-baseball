# LG 야구 프로젝트 모델링 학습 가이드

## 목적

이 자료의 목표는 최종 코드를 그대로 복제하는 것이 아니라, 왜 어떤 모델은 일반화하고 어떤 모델은 무너졌는지 수학·검증·구현의 세 관점에서 다시 배우는 것이다. 6주 과정으로 설계했으며 매주 하나의 재현 산출물을 남긴다.

## 1주차 — Brier score와 확률 보정

### 공부할 개념

- proper scoring rule
- Brier score의 reliability·resolution·uncertainty 분해
- calibration intercept와 slope
- Platt scaling, isotonic regression, beta calibration

### 이 프로젝트에서 볼 사례

- R 전용 Platt 공식 +33.74
- reverse isotonic 공식 +0.90
- 한 해 Platt 후보 +80.71→−215.64
- v51 이후 로컬→공식 전이율 0.11~0.26

### 재현 과제

2021~2024 walk-forward 예측에 대해 연도·R/F별 calibration curve를 만든다. 원본, Platt, isotonic의 Brier decomposition을 비교하고 보정 계수를 선택 연도와 확인 연도로 나눈다.

### 통과 기준

보정 후 전체 Brier만 보고 결론 내리지 않고, reliability 개선이 resolution 손실을 상쇄하는지 설명할 수 있어야 한다.

## 2주차 — 시간 외삽과 드리프트

### 공부할 개념

- covariate shift, label shift, concept drift
- rolling-origin evaluation
- intercept drift와 conditional drift
- online updating과 prequential evaluation

### 이 프로젝트에서 볼 사례

- 성공률 2019 .5495→2024 .4897
- 2023→2024 월 구성비 −0.047%p vs 월 내부 −1.299%p
- 최근성 R4 +10.86→−31.24
- 시즌 profile +63.35→−43.25

### 재현 과제

연도별 실제 성공률, 예측 평균, calibration intercept를 분리한다. 월·손·base_state에 대해 구성비와 그룹내 변화로 분해한다. “직전 연도 전체”, “직전 연도 후반”, “최근 3년” prior를 선택 연도 없이 비교한다.

### 통과 기준

2024 실패를 단순히 ‘분포가 달랐다’고 말하지 않고, 어떤 항이 얼마나 이동했는지 수치로 보여야 한다.

## 3주차 — 계층형 확률 모델과 shrinkage

### 공부할 개념

- Beta-Binomial 부분 풀링
- empirical Bayes
- random intercept / random slope
- 표본수 기반 shrinkage와 편향-분산 trade-off

### 이 프로젝트에서 볼 사례

- 투수 순위 안정성 .674, 타자 .070
- 고표본 투수의 2023→2024 성공률 순위 .794
- 시즌 누적 K=100 α=.05: 2024 +0.21, CI가 0 포함
- raw level anchor: 2024 −12.96

### 재현 과제

다음 세 모델을 같은 walk-forward 행에서 비교한다.

1. 리그 평균만 쓰는 모델.
2. 투수별 Beta-Binomial 수축 모델.
3. `연도 절편 + 수축된 전년도 투수 상대효과 + 시즌 내 업데이트` 모델.

성공률뿐 아니라 reverse/middle/other를 Dirichlet-Multinomial 또는 독립 로짓으로 확장한다.

### 통과 기준

누적 투구수가 커질수록 posterior variance가 줄어드는 것과 미래 연도 절편 편향이 남는 것을 구분해 설명해야 한다.

## 4주차 — 부스팅과 표현의 중복

### 공부할 개념

- CatBoost ordered target statistics
- 범주형 ID의 누수 없는 인코딩
- feature ablation과 conditional permutation importance
- feature novelty vs interpretability

### 이 프로젝트에서 볼 사례

- 정적 투수 TrackMan −12
- PCA cluster −21.2
- pitcher embedding −14.1
- `pitcher_id`가 있는 모델에 pitcher 평균을 다시 넣은 실패

### 재현 과제

`pitcher_id` 포함/제외 × 정적 투수 통계 포함/제외 2×2 실험을 paired seed로 돌린다. 단순 importance 대신 기준 모델 잔차에 대한 추가 설명력을 측정한다.

### 통과 기준

피처가 target과 상관이 있어도 증분 BSS가 0일 수 있는 이유를 조건부 정보 관점에서 설명해야 한다.

## 5주차 — 앙상블과 잔차 상관

### 공부할 개념

- bias-variance-covariance decomposition
- out-of-fold stacking
- constrained non-negative weights
- residual correlation matrix
- diversity-accuracy trade-off

### 이 프로젝트에서 볼 사례

- HGB 단독 741.8이 블렌드 +18.3
- LGBM 개선형이 상관 증가로 블렌드 악화
- TabM 큰 가중치 −67.72, R 5% 공식 +3.66
- joint weight sweep +36.76→−25.67

### 재현 과제

각 멤버의 단독 BSS, 기준 잔차와의 상관, 다른 멤버 잔차와의 상관을 표로 만든다. 2022에서 weight를 고르고 2023·2024에 동결한다. unconstrained, non-negative, 최대 가중치 0.1을 비교한다.

### 통과 기준

‘좋은 모델을 더했다’가 아니라 ‘어떤 잔차 방향이 얼마나 새로웠는가’로 앙상블을 설명해야 한다.

## 6주차 — 실험 설계와 불확실성

### 공부할 개념

- paired experiment
- cluster bootstrap
- multiple comparisons와 winner's curse
- 최소 검출 효과
- sequential testing과 holdout 소진

### 이 프로젝트에서 볼 사례

- seed 차이 최대 26.4 BSS
- 랜덤 14피처가 저용량에서 +24.9
- 타자 R4 +6.57, CI −35.78~+48.91
- 176개 구간 설정에서 랜덤 대조군과 비슷한 극값

### 재현 과제

투수 cluster bootstrap으로 후보별 증분 CI를 만든다. 실제 피처 블록과 동일 크기의 랜덤 피처 블록을 20회 생성해 winner's curse를 측정한다. 실험 수에 따라 채택 임계값이 어떻게 달라지는지 그린다.

### 통과 기준

점추정이 양수라는 이유만으로 채택하지 않고, 효과 크기·CI·탐색 횟수·배포 비용을 함께 판단해야 한다.

## 최종 재구축 프로젝트

### 모델

1. 계층형 logistic 기준 모델.
2. CatBoost 기준 모델.
3. CatBoost가 계층형 모델 잔차에 주는 증분.
4. HGB/NN/TabM 중 잔차 상관이 가장 낮은 하나를 최대 5% 결합.

### 검증

- train→validation: 2019~21→2022, 2019~22→2023.
- frozen confirmation: 2019~23→2024.
- 모든 후보는 같은 행과 climatology를 사용.
- 투수 cluster bootstrap CI와 랜덤 대조군 포함.
- 2024는 한 번만 연다.

### 산출물

- 데이터 계보와 as-of 피처 명세.
- 모델 카드 3장.
- calibration·drift·잔차 상관 그림.
- 채택/기각 원장.
- clean environment에서 재현되는 추론 패키지.

## 추천 읽기 순서

1. `PORTFOLIO.md` — 전체 문제와 결과.
2. `04_EXPERIMENT_PROTOCOL.md` — 원래 검증 규칙.
3. `06_FAILURE_REGISTRY.md` — 왜 실패했는지.
4. `diagnostic_results.json` — 드리프트의 수치 근거.
5. `EXPERIMENT_LEDGER.csv` — 사후 재판정.

이 순서로 보면 ‘어떤 모델을 썼는가’보다 ‘왜 그 증거를 믿을 수 있는가’를 먼저 익힐 수 있다.
