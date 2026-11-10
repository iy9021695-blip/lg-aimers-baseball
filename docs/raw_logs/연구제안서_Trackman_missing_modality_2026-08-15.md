# 2025 Trackman 부재 문제 — Missing-Modality Probabilistic Inference 연구제안서

생성일: 2026-08-15 · 근거문서: `가설검증_전체총정리_2026-08-15.md` 내 트랙맨 관련 실험 전수(TM-*, TEAMMATE-*, IND-*, EDA19, METHOD-INVERT3, DISTILL-* 총 30건+)

---

## 0. 내부 분석 (10문항)

**1) Trackman oracle ceiling** — `TM-real8-multiseed-2year-CEILING`: 현재 투구의 실측 8개 물리량(induced_vert_break/rel_speed/zone_speed/extension/spin_rate 등)을 m105+exp_ctrl에 직접 추가, 4시드×2년 정직검증. **2024 ALL+34.37(R+27.89,F+82.58), 2023 ALL+43.49(R+33.83,F+126.10)** — 양쪽 연도 크고 일관되게 양수. Partial correlation(기존 `asof_pitcher_success_rate`로 통제)이 raw correlation과 거의 동일 — **물리신호가 기존 행동기반 피처와 거의 독립적**임을 확인(정보 중복 아님).

**2) Deployable Trackman 실험 목록(10종+)** — plain 시즌평균(`causal-prior-season`), 구종별분리+표준편차(`pitchtype-var`), 매칭신뢰도필터+파생비율(`confidence-filtered`), halflife가중+최근시즌+min/max(`fastbatch-halflife-recent-minmax`), 최소표본게이팅+z-score(`gate-solo-zscore`), 추세/최신성(`trend-recency`), 매치퀄리티복합지수(`matchquality-composite`), 팀/카테고리집계(`team-category`), kNN차용(`knn-borrow`), task-weighted재구성(`task-weighted-recon`), quantile앙상블(`quantile-ensemble`), 팀원 20피처 handoff(`TEAMMATE-trackman20`), 오토인코더잠재(`IND1-autoencoder-latent`), 백분위/팀랭크/R-F분리/PCA(`IND2-4-19-batch2`).

**3) 각 실험의 representation** — 전부 예외없이 **하나의 스칼라(혹은 스칼라 벡터)로 수렴**: 평균, 표준편차, min/max, z-score, 엔트로피, PCA 1축, 오토인코더 3차원(그마저 회귀로 점추정), quantile 3점(10/50/90%조차 CatBoost엔 그냥 3개의 독립 스칼라 입력일 뿐 분포로 다뤄지지 않음), kNN차용값(이웃평균 = 여전히 점추정).

**4) signal이 사라지는 단계** — oracle(+34~43)에서 배포가능판(+0.1~+2.5, 유일하게 `trend-recency`만 음수)으로 갈 때 **신호의 90%+ 가 요약(summarization) 단계에서 이미 소실**됨. 매칭 커버리지는 병목이 아니었음(`team-category`/`knn-borrow` 100%커버리지에도 노이즈수준 동일) — 순수하게 "무엇을 요약하든" 신호가 사라짐.

**5) 실제 탐색된 search space** — point reconstruction(개별/재구성), aggregation 변형(평균/분산/구종분리/신뢰도필터/halflife/트렌드/z-score/매치퀄리티/팀집계), kNN point borrowing, 오토인코더 point latent, quantile point ensemble, response distillation(teacher soft-label, v2/v3), multitask 다양성멤버(METHOD-INVERT3, 2023-only 효과).

**6) 거의 안 건드린 search space** — ① **outcome-aware 조건부 분포/marginalization**(∫P(Y|X,Z)P(Z|X)dZ 형태로 실제 구현된 사례 전무 — quantile-ensemble이 가장 근접했으나 여전히 점추정 3개를 피처로 CatBoost에 넘길 뿐). ② **retrieval을 "값 자체"가 아니라 "outcome model 통과 후 평균"으로 쓰는 것**(kNN-borrow는 이웃의 Z값을 평균해서 피처로 씀 — g(X,Z)를 거치지 않음). ③ **discrete latent archetype + 조건부 marginalization**(오토인코더는 continuous latent를 point regression으로 예측했을 뿐, 확률적 posterior 아님). ④ **residual-이 아닌 training-derived recoverability gating**(기존 게이팅은 전부 표본크기/매칭신뢰도라는 crude threshold였지 "이 방법이 실제로 oracle을 얼마나 잘 복원하는지"를 훈련데이터에서 직접 측정한 적 없음). ⑤ **구종별 별도 outcome model(mixture-of-experts on g)** — 구종별 분리는 항상 "구종별 요약피처"였지 "구종별 다른 g함수" 형태는 없었음.

**7) 실패들이 공유하는 가정** — "Z를 더 정교하게 요약/예측하면(더 나은 aggregation, 더 나은 reconstruction model) 결국 신호가 살아난다"는 가정. 이는 **f(E[Z|X]) = E[f(Z)|X]로 암묵적으로 가정**하는 것과 같다(Z→Y 관계가 선형이거나, 요약통계가 g의 모든 유효정보를 보존한다고 가정).

**8) 틀렸을 가능성이 높은 가정** — g(X,Z)(=oracle 모델, m105+trackman8)가 **비선형**이면 이 가정은 수학적으로 성립하지 않는다(Jensen's gap). 실측으로도 근거 있음: `TM-quantile-ensemble`(분포 정보 일부 제공, quantile 3점)이 `TM-causal-prior-season`(단일 평균)보다 근소하게 나은 방향(+1.18 vs +0.36, 2024기준)을 보였다 — 완전한 증거는 아니지만 "분포정보 제공이 점추정보다 유리할 수 있다"는 방향과 일치. 또한 재구성 모델 자체 품질(`TM-recon_quality_audit`: r=0.33~0.50)이 낮지 않음에도 실블렌드 효과가 없었던 것(`TM-recon5`)은, 문제가 "재구성 모델의 정확도"가 아니라 "그 재구성값을 point로 꽂아 쓰는 방식" 자체에 있을 가능성을 시사.

**9) 2025 single-row inference에서 사용 가능한 정보** — test row 자기 자신의 `pitcher_id, pitch_type 기대분포(pn_*), count_state, game_type, season` 등 기존 115피처 전부 + **2019~2024 training data에 존재하는 그 투수(및 유사투수)의 실측 Trackman 이력 전체**(단일 스칼라로 미리 요약하지 않고 원본 관측치 집합으로 보존 가능).

**10) Theoretical recoverable upper bound** — 아래 Meta-analysis §1,§2에서 정량적으로 다룸. 사전결론만 말하면: persistent skill 기반 재구성이 oracle의 1~12%만 회수했다는 실측(`TM-causal-prior-season`)은 **oracle 신호의 대부분이 pitch-level 순간 실현치(실질적으로 irreducible)**임을 강하게 시사 — 상한선 자체가 +34~43 전체가 아니라 그보다 훨씬 작을 가능성이 높다는 걸 솔직히 인정해야 함.

---

## 1. 최종 후보 (4개 — 품질 우선, 억지로 7개 안 채움)

| # | 이름 | 핵심 메커니즘 | 기대가치 |
|---|---|---|---|
| 1 | **Retrieval-Marginalized Oracle Response** | P(Z｜X) 검색 후 고정 oracle g(X,Z)를 거쳐 사후평균 | 78 |
| 2 | **Outcome-Aware Discrete Physical-State Posterior** | Y를 아는 상태에서 정의된 latent archetype S의 확률적 marginalization | 68 |
| 3 | **Training-Derived Recoverability Gate (non-residual)** | 훈련데이터 cross-fit으로 측정한 "이 방법이 oracle을 얼마나 잘 복원하는가" 기반 적응적 신뢰 | 63 |
| 4 | **Hierarchical Pitch-Type Mixture-of-Experts State Library** | 구종별 별도 g_k + 투수→유사투수군→리그 계층적 검색 백오프 | 66 |

---

## Hypothesis 1 — Retrieval-Marginalized Oracle Response

### 핵심 연구 질문
현재 투구의 진짜 물리상태 Z를 하나의 점으로 추정하는 대신, 훈련데이터에서 그 투수(및 그 구종상황)의 **실측 Z 분포 자체를 검색**하고, 이미 검증된 **비선형 oracle 반응함수 g(X,Z)**를 그 분포 전체에 대해 평균하면 2025 test row 하나에 대해서도 oracle 신호의 의미있는 일부를 안전하게 회수할 수 있는가?

### 핵심 아이디어
`TM-real8`에서 이미 학습·검증된 "m105+trackman8" CatBoost 모델을 g(X,Z)=P(Y=1|X,Z)로 재사용한다(신규 모델 학습 불필요). 2025 test row x*가 주어지면, 그 투수(또는 백오프 시 유사투수군)의 **훈련데이터 내 실측 Z 관측치 집합** {Z_1,...,Z_J}을 검색하고, 각 Z_j에 대한 유사도 가중치 w_j(x*)(구종기대확률 pn_* 및 count-state 근접도 기반)를 구해 g(x*, Z_j)를 가중평균한다. 이는 "Z를 하나로 요약해서 넣는" 기존 모든 배포가능판과 근본적으로 다르다 — **요약은 검색 이후, g 통과 이후**에 일어난다.

### 2025 test 한 행이 들어왔을 때 정확히 무엇을 하는가
1. x*의 `pitcher_id`, `count_state`, `pn_fastball/breaking/offspeed`(기대구종분포, 이미 존재하는 안전한 as-of 피처)를 읽는다.
2. **훈련데이터**(2019~2024)에서 이 pitcher_id의 실측 Trackman 관측행들을 조회한다(사전에 구축된 정적 라이브러리 — 2025 데이터 아님, 오직 훈련시점에 고정).
3. 각 후보 Z_j에 그 투구의 pitch_type_group이 x*의 기대구종분포(pn_k)와 얼마나 맞는지, 그리고 시즌 recency(halflife)로 가중치 w_j를 계산 — 이 가중치는 **x*와 훈련 라이브러리만으로 계산**되며 다른 2025 행을 전혀 참조하지 않는다.
4. 그 투수의 매칭 이력이 없으면(약 15~20%) 3단계 백오프: 유사투수군(같은 pitcher_hand×experience_bucket×pitchmix유형) 라이브러리로 대체, 그마저 없으면 v28(트랙맨 미사용)로 폴백.
5. `P(Y=1|x*) = Σ_j w_j(x*) · g(x*, Z_j)` 를 계산 — g는 훈련시 이미 고정된 oracle 모델.
6. 이 값을 신규 다양성 멤버로 v28 최종블렌드에 honest alpha로 편입.

### 수학적 formulation
`P(Y=1|X=x*) ≈ Σ_{j∈retrieval(x*)} w_j(x*) · g(x*, Z_j)`, where `Σ_j w_j(x*) = 1`, `g(X,Z) = P(Y=1|X,Z)`(oracle 모델, 훈련시 고정), `w_j(x*) ∝ K_pitchtype(pn(x*), type(Z_j)) · K_recency(season(Z_j))`. 이는 `∫P(Y|X,Z)P(Z|X)dZ`의 empirical/Monte-Carlo 근사이며, P(Z|X)를 커널기반 nonparametric으로 대체한 것.

### 왜 historical Trackman이 도움이 되는가
2025 Z는 전혀 모르지만, **"이 투수가 물리적으로 어떤 상태들을 실현해왔는가"의 분포**는 훈련데이터로 완전히 알 수 있다. 그 분포를 g(고정된 비선형 함수)에 통과시켜 평균 내면, "이 투수가 오늘 던질 만한 물리상태들 각각에서 control_success 확률이 얼마일지"의 기대값을 얻는다 — 오늘의 정확한 Z는 몰라도 **"가능한 Z들에서 Y가 어떻게 반응하는지"**라는 지식은 온전히 훈련데이터에서 나온다.

### 왜 기존 v28이 이것을 스스로 학습하기 어려운가
v28(m105, 115피처)은 Z 자체를 입력으로 받아본 적이 없다 — Z와 Y 사이의 비선형 반응함수를 배울 기회 자체가 없었다. `asof_pitcher_success_rate` 등 행동적 요약치는 Z의 **관측된 결과(성공여부)**만 담지, Z의 **물리적 원인구조**는 담지 않는다. g(X,Z)는 오직 실측 Z가 피처로 주어졌을 때만(TM-real8 실험처럼) 학습 가능했다.

### 기존 Trackman 실험에서 나오는 근거
① `TM-real8-multiseed-2year-CEILING`: g(X,Z)가 실제로 강력하고 안정적(+34/+43)임을 이미 증명 — 이 가설은 그 검증된 g를 재사용할 뿐 새로 만들 필요 없음. ② `TM-knn-borrow-DEPLOYABLE`(100%커버리지에도 노이즈, +0.38/+2.53): kNN으로 이웃의 **Z 평균값**을 피처로 만들어 CatBoost를 **재학습**했다 — 이건 여전히 "검색→평균→점추정→새 g' 학습"이라 Jensen's gap 문제를 그대로 안고 있다. ③ `TM-quantile-ensemble-DEPLOYABLE`(분포정보 일부 제공, +1.18/-1.33, 부호불일치하나 방향성 있음): quantile 3점을 피처로 준 것도 여전히 점추정 3개일 뿐, g를 거치지 않고 CatBoost가 스스로 재구성해야 했다.

### 가장 가까운 기존 실험
`TM-knn-borrow-DEPLOYABLE`(kNN 검색 방식은 유사), `TM-real8-multiseed-2year-CEILING`(g 자체는 여기서 이미 검증됨).

### 기존 실험과 본질적으로 다른 이유
`TM-knn-borrow`는 **검색 → Z값 평균 → 새 모델 g'(X, Z_hat) 학습**이다. 이 제안은 **검색 → 각 Z_j를 이미 검증된 g에 개별 통과 → g 출력을 평균**이다. 전자는 `f(E[Z|X])`, 후자는 `E[f(Z)|X]`에 대응한다 — g가 비선형이면 수학적으로 다른 양이며, 이는 "point estimate → conditional distribution / outcome-aware marginalization"이라는, 사용자가 명시한 "본질적 차이" 기준에 정확히 부합한다.

### 필요한 training data
`train_matrix.parquet`(pitcher_id, count_state, pn_fastball/breaking/offspeed, season, control_success), Trackman 매칭 서브셋(pitcher_id, pitch_type_group, 8개 물리량, season) — `TM-real8` 실험에서 이미 구축된 매칭 테이블 재사용 가능. Y는 훈련데이터의 control_success(oracle g 학습용, 이미 완료됨).

### Training procedure
1. (완료됨) oracle g = `TM-real8`의 m105+trackman8 CatBoost, 4시드.
2. 투수별(및 백오프용 유사투수군별) Trackman 관측 라이브러리 구축(pitcher_id → 해당 투수의 전체 실측 Z 리스트, pitch_type_group·season 메타 포함) — 훈련데이터만 사용.
3. 검증셋(2023/2024)의 각 행에 대해 위 inference flow(§2025 test 한 행) 실행, 결과를 신규 다양성 멤버로 저장.
4. honest alpha로 v28 최종블렌드에 편입, 최적 alpha 탐색.

### Single-row inference
2025 test row 하나 x*만 주어져도: (a) pitcher_id로 사전구축된(훈련시 고정) 라이브러리를 조회, (b) x* 자신의 pn_*/count_state로 가중치 계산, (c) 각 Z_j를 고정된 g(x*, Z_j)에 통과, (d) 가중평균 — 전부 x*와 훈련시 고정된 자료구조만으로 완결. 다른 2025 행 불필요.

### DACON / leakage safety
라이브러리(Z 관측치, 가중치 커널 파라미터)는 **훈련데이터로만** 구축되고 고정된다. g도 훈련데이터로만 학습된 고정 모델이다. x*가 참조하는 것은 자기 자신의 pitcher_id/pn_*/count_state(이미 안전하게 존재하는 피처)와 이 고정 라이브러리·고정 g뿐 — 다른 test row 전혀 불필요, row-independence 완전 충족.

### 예상 효과
- 2023 ΔBSS: **+1 ~ +10** (신뢰도: 중간)
- 2024 ΔBSS: **0 ~ +7** (신뢰도: 중간)
- 2025 ΔBSS: 위 범위와 유사하되, **매칭 커버리지(~80%)가 그대로면 나머지 20%는 순수 v28 수준** — 가중평균 시 희석 고려 필요(신뢰도: 낮음-중간)

### +5 BSS가 가능한 구조적 이유
Jensen's gap의 크기는 g의 비선형성과 P(Z|X)의 분산에 비례한다. `TM-real8`의 partial correlation이 raw correlation과 거의 같다는 사실은 g가 X의 다른 정보로는 예측 안 되는 **진짜 새로운 비선형 반응**을 갖고 있다는 뜻이고, 투수 개인의 Z 분산(구종별 물리량 산포)이 상당히 크다는 것도 이미 EDA로 확인됨(decile range가 pitch_type별로 최대 9%p대) — 두 조건(g의 비선형성 + Z의 큰 개인내 분산) 모두 충족되어 있어, "요약 없이 분포 그대로 g에 태우는" 방식이 요약-후-투입 방식보다 유의미하게 큰 차이를 낼 여지가 실제로 존재한다. 단, 이는 **가능성**이지 확정이 아니며, 아래 반박도 진지하게 고려해야 한다.

### 이 가설을 가장 강하게 반박하는 기존 결과
`TM-team-category-DEPLOYABLE`(팀/카테고리 집계, 100%에 가까운 커버리지에도 노이즈) — "커버리지를 최대화해도 신호가 안 산다"는 선례. 만약 이 결과의 진짜 원인이 "요약이 나빠서"가 아니라 **애초에 Z의 개인내 변동성 대부분이 예측불가능한 pitch-level 실현치**(Meta-analysis §1에서 다룸)라면, 아무리 정교하게 검색·마진화해도 회수할 신호 자체가 별로 없을 수 있다 — 이 리스크를 아래 falsification test로 가장 먼저 확인해야 한다.

### 실패한다면 무엇을 의미하는가
"Jensen's gap" 가설이 틀렸거나, 설령 맞더라도 그 gap의 크기가 실질적 BSS 개선을 낼 만큼 크지 않다는 뜻 — 이는 oracle 신호 대부분이 진짜로 pitch-level irreducible noise라는 Meta-analysis §1의 "pessimistic" 시나리오를 강하게 지지하는 증거가 되며, historical Trackman 활용 방향 전체를 최종적으로 닫는 결정적 근거가 됨(단순 요약 실패와 달리, "이론적으로 가능한 최선의 방법조차 실패"라는 훨씬 강한 결론).

### 가장 싼 falsification test
CatBoost 재학습·본블렌드 없이: **훈련데이터 내에서** 각 매칭행에 대해 (a) 그 행의 진짜 g(x,z_true)와 (b) 그 행을 제외한 나머지 라이브러리로 계산한 마진화값 Σw_j g(x,z_j)의 **상관/오차**를 leave-one-out으로 비교. 마진화값이 baseline v28보다 g(x,z_true)에 유의미하게 더 가깝지 않다면(즉 마진화가 실제로 oracle에 가까워지지 못한다면) 즉시 기각 — pandas+numpy, 신규학습 없이 수십분 내 가능.

### Full validation
Falsification 통과시 2023/2024 walk-forward, 4시드, R/F 세그먼트별, honest alpha 스윕, 가능하면 2022 스트레스테스트(단 2022 인프라 부재로 비용 큼).

### 기대가치: **78**

---

## Hypothesis 2 — Outcome-Aware Discrete Physical-State Posterior

### 핵심 연구 질문
Z 원값을 직접 다루는 대신, **Y와의 관계가 명확히 갈리는 소수의 이산 물리적 실행상태(archetype)**를 먼저 정의하고, 2025 test row에 대해서는 그 archetype의 사후확률만 추정해 marginalize하면 point-latent 접근(오토인코더 등)이 놓친 신호를 잡을 수 있는가?

### 핵심 아이디어
Trackman 매칭 훈련행에서 (Z, Y) 쌍을 이용해 **Y를 직접 반영한 방식으로** K개(4~8) 이산 실행상태 S를 정의한다(예: 잔차-증강 공간에서 클러스터링, 혹은 g의 국소 민감도가 유사한 행끼리 묶는 방식). 이후 (a) 매칭 안 된 훈련행 전체에 대해 X만으로 S를 예측하는 분류기 h(X)→P(S|X)를 훈련하고, (b) 각 archetype 내에서의 조건부 성공률 E[Y|X,S]를 (해당 archetype 매칭행들로) 추정한 뒤, (c) 2025 test row는 h(x*)로 S의 사후확률분포를 얻고 그 분포로 marginalize한다.

### 2025 test 한 행이 들어왔을 때 정확히 무엇을 하는가
1. x*의 기존 115피처(X)를 h(훈련된 archetype 분류기)에 통과시켜 `P(S=s|x*)`(K개 확률) 획득.
2. 각 archetype s에 대해 사전 추정된 `E[Y|X_context,S=s]`(카운트/구종상황별로 세분화된 훈련데이터 기반 조건부 성공률 테이블)를 x*의 context로 조회.
3. `P(Y=1|x*) = Σ_s P(S=s|x*) · E[Y|context(x*), S=s]`.
4. archetype 분류기가 불확실(엔트로피 높음)하면 균등분포에 가까워지므로 자연스럽게 v28 수준으로 수렴(별도 게이트 불필요).

### 수학적 formulation
`P(Y=1|X=x*) = Σ_{s=1}^{K} P(S=s|X=x*) · E[Y|context(x*), S=s]`, `S`는 훈련시 (Z,Y) 결합공간에서 정의된 이산 latent, `h(X)=P(S|X)`는 X만으로 학습된 분류기(2025에 안전하게 적용 가능).

### 왜 historical Trackman이 도움이 되는가
S 자체는 Z(물리량)로부터 정의되므로 훈련데이터의 물리정보를 담고 있고, h(X)는 "이 상황/이 투수가 어떤 물리적 실행상태를 보일 가능성이 높은가"를 X만으로 학습한다 — 즉 Z는 **S의 정의와 h의 학습 라벨링**에만 쓰이고, 2025 추론에는 전혀 필요 없다.

### 왜 기존 v28이 이것을 스스로 학습하기 어려운가
v28은 애초에 "물리적 실행상태"라는 개념 자체를 표현할 좌표축이 없다 — 115피처는 전부 행동적 결과(성공률, 구종비율)이지 실행품질(release consistency, movement archetype) 축이 아니다. 이런 축은 오직 Z가 관측된 행에서만 정의 가능하고, 그걸 X만으로 예측하도록 별도 학습해야 다른 행에 전이된다.

### 기존 Trackman 실험에서 나오는 근거
① `IND1-autoencoder-latent`(오토인코더 3차원 잠재, +0.14/+0.35, 노이즈): 딥러닝 기반 latent도 실패했으나 이는 **비지도**(Y를 전혀 안 봄) + **연속 회귀**(점추정) 방식이었다. ② `TM-recon_quality_audit`(재구성 품질 r=0.33~0.50): Z 자체를 잘 재구성해도 그게 곧 Y에 도움되는 정보는 아니라는 걸 시사 — Y-aware하게 압축해야 할 이유. ③ `TM-residual-vs-raw-ceiling`(원값 대비 잔차화해도 58% 신호 유지): Z의 정보가 기존피처로 부분설명되지만 대부분 남는다 — 이산 archetype으로 압축해도 잔여신호가 살아있을 여지.

### 가장 가까운 기존 실험
`IND1-autoencoder-latent`(latent 표현 아이디어의 원조, 단 비지도+점추정).

### 기존 실험과 본질적으로 다른 이유
오토인코더는 (a) **비지도**(Z를 복원하는 것이 목표, Y는 관여 안 함) (b) **연속값 회귀**(point estimate). 이 제안은 (a) **Y-aware**(archetype 자체가 Y와의 관계로 정의됨, 즉 archetype이 다르면 실제로 성공률이 달라지도록 설계) (b) **이산 확률분포 marginalization**(회귀 아님, posterior 가중평균). "point regression → probabilistic posterior + marginalization"은 사용자가 명시한 본질적 차이 기준(latent state probability)에 해당.

### 필요한 training data
Trackman 매칭 서브셋(pitcher_id, 8물리량, pitch_type_group, Y), 매칭 안 된 전체 훈련데이터(X, Y), context 변수(count_state, pitch_type_group 기대분포).

### Training procedure
1. 매칭행에서 (Z, resid_from_v28) 결합공간에 클러스터링(K그리드 4~8) → S 라벨 부여.
2. 매칭행으로 archetype별 context-조건부 E[Y|context,S] 테이블 추정(halflife가중).
3. 전체 훈련행(매칭여부 무관, S라벨은 매칭행만 있음)으로 h(X)→P(S|X) 분류기 훈련(라벨 있는 매칭행만으로 지도학습, X는 기존 115피처 사용 가능).
4. 검증셋에 위 inference flow 적용, 신규 멤버로 v28에 편입.

### Single-row inference
x* → h(x*) → K개 확률 → 각 archetype의 조회테이블값과 가중합 → 최종 확률. 다른 행 불필요.

### DACON / leakage safety
h와 조회테이블 모두 훈련데이터로만 적합, 고정. x*는 자기 X만 h에 입력 — 안전.

### 예상 효과
- 2023 ΔBSS: **-2 ~ +6**
- 2024 ΔBSS: **-2 ~ +4**
- 2025 ΔBSS: 유사(신뢰도: 낮음-중간, 오토인코더 선례가 실질적 반증이라 보수적으로 평가)

### +5 BSS가 가능한 구조적 이유
오토인코더가 실패한 이유가 "비지도라 Y와 무관한 축에 정보를 낭비했기 때문"이라면, Y-aware하게 재정의된 archetype은 원리상 더 효율적으로 신호를 압축할 수 있다. 다만 이는 검증 안 된 가정이며, 아래에서 정직하게 반박한다.

### 이 가설을 가장 강하게 반박하는 기존 결과
`IND1-autoencoder-latent`(딥러닝 기반 latent도 노이즈수준)와 `EDA19-tm-pitch-entropy`(pitcher-level 상관 0.144로 세션 최고였음에도 row-level 실블렌드 무효과, +0.59/-0.08) — **"압축방식을 바꿔도 결국 노이즈로 수렴한다"**는 매우 일관된 패턴이 이 가설에도 그대로 적용될 위험이 실재.

### 실패한다면 무엇을 의미하는가
"압축 방식(비지도 vs 지도, 연속 vs 이산)의 차이가 문제가 아니라, Z→Y 관계에서 X로 예측 가능한 부분 자체가 원래 작다"는 결론이 강화됨 — H1(Hypothesis 1)의 예상 성공확률에도 하향 조정 근거가 됨(둘 다 실패시 Meta-analysis §3 "point-estimate collapse"보다 "irreducible pitch-level randomness"가 진짜 원인일 가능성이 높아짐).

### 가장 싼 falsification test
클러스터링 후(h 학습 전) **매칭행 내에서** archetype S가 실제로 성공률을 유의미하게 가르는지(ANOVA/그룹간 분산) 확인 — 만약 K개 그룹의 성공률이 거의 동일하면(archetype이 outcome-informative하지 않으면) h를 학습할 필요도 없이 즉시 기각. 수분 내 가능.

### Full validation
falsification 통과시 h 훈련, 2023/2024 walk-forward, 4시드.

### 기대가치: **68**

---

## Hypothesis 3 — Training-Derived Recoverability Gate (non-residual)

### 핵심 연구 질문
Historical Trackman 기반 추정이 어떤 test row에서는 신뢰할 만하고 어떤 행에서는 그렇지 않은지를, **검증셋 잔차가 아니라 훈련데이터 자체의 cross-fit 검증**으로 미리 알아내 적응적으로 사용할 수 있는가?

### 핵심 아이디어
훈련데이터의 Trackman 매칭행들에 대해서만은 **진짜 Z**를 알고 있으므로, "검색 기반 추정이 실제 oracle과 얼마나 가까운가"를 그 매칭행들에서 직접(leave-one-out으로) 측정할 수 있다. 이 일치도를 X의 함수로 학습해 `recoverability(X)` 스코어를 만들고, 2025 행은 이 스코어로 (H1 등의) Trackman-marginalized 예측과 v28 예측 사이를 적응적으로 블렌딩한다.

### 2025 test 한 행이 들어왔을 때 정확히 무엇을 하는가
1. x*에 대해 H1 방식(또는 임의의 검색기반 추정법)으로 `p_trackman(x*)` 계산.
2. x*의 (pitcher_id 매칭이력 크기, 구종확신도 pn_max, season recency 등) 특징을 미리 훈련된 `recoverability(X)` 회귀모델에 입력해 신뢰도 r(x*)∈[0,1] 획득.
3. `P(Y=1|x*) = r(x*)·p_trackman(x*) + (1-r(x*))·p_v28(x*)`.

### 수학적 formulation
`r(X) = E_train[1 - |g(x,z_true) - marginalized(x)| / scale | X]`(훈련 매칭행에서 leave-one-out으로 측정한 "마진화 추정이 진짜 oracle에 얼마나 가까운가"를 X의 함수로 회귀). `P(Y|x*) = r(x*)p_trackman(x*) + (1-r(x*))p_v28(x*)`.

### 왜 historical Trackman이 도움이 되는가
훈련 매칭행에서는 Z_true를 알고 있어 "검색기반 방법이 실제로 얼마나 잘 맞았는지"를 직접 측정 가능 — 이 **측정 자체가 historical Trackman을 쓰는 것**이며, 그 결과(신뢰도 패턴)를 X만으로 일반화해 2025에 적용한다.

### 왜 기존 v28이 이것을 스스로 학습하기 어려운가
v28엔 애초에 "Trackman 기반 보조예측"이라는 개념이 없으므로 그 신뢰도를 학습할 대상 자체가 없다. 이는 H1/H2 같은 새 예측원을 **잘 쓰기 위한 메타학습**이라 v28 단독 구조로는 표현 불가능한 레이어.

### 기존 Trackman 실험에서 나오는 근거
① `TM-gate-solo-zscore-DEPLOYABLE`(n≥30 최소표본 게이팅, +0.10/+2.26): 게이팅 시도했으나 **표본크기라는 crude proxy**만 썼지 "실제 복원 정확도"를 측정하지 않음. ② `TM-confidence-filtered-DEPLOYABLE`(매칭신뢰도 share≥0.9, +0.37/-2.88): 이것도 매칭 자체의 confidence이지 **outcome 복원력**이 아님(실제로 share≥0.9가 925982/932479=99.3%라 사실상 no-op이었음이 확인됨 — crude threshold의 한계를 실증). ③ `D14-uncertainty_routing`(멤버간 불일치 상위20%→단순평균, -4.38, REJECTED): "불확실성 기반 라우팅"이라는 상위개념은 이미 실패했으나, 그건 **행별 즉각적 불일치**였지 이번처럼 **훈련데이터에서 사전측정된 방법론 신뢰도**가 아님.

### 가장 가까운 기존 실험
`TM-gate-solo-zscore-DEPLOYABLE`, `TM-confidence-filtered-DEPLOYABLE`(둘 다 crude threshold 게이팅), `D14-uncertainty_routing`(다른 종류의 불확실성 게이팅, 명시적으로 residual 기반이라 이번 제안과 다름).

### 기존 실험과 본질적으로 다른 이유
기존 게이팅은 전부 "매칭이 됐는가/표본이 충분한가"라는 **입력측 crude proxy**였다. 이번 제안은 "이 방법이 (검증셋이 아니라 훈련데이터 자체에서) 실제로 정답에 얼마나 가까웠는가"를 **직접 측정한 출력측 신뢰도**다 — 사용자가 명시적으로 금지한 "validation residual gate"가 아니라 **training-data cross-fit**이라는 점이 핵심 차이(둘을 혼동하지 않도록 구현시 반드시 훈련 매칭행만 사용).

### 필요한 training data
Trackman 매칭 훈련행(Z_true 보유), H1의 마진화 추정치(같은 훈련행에 leave-one-out 적용), 매칭 관련 메타(이력크기, 구종확신도, recency).

### Training procedure
1. 매칭 훈련행 각각에 대해 leave-one-out 마진화 추정 vs 실제 g(x,z_true) 오차 계산.
2. 이 오차(혹은 1-오차=신뢰도)를 타겟으로, X의 메타피처(매칭이력크기, pn_max, recency)로 회귀모델 r(X) 훈련.
3. 검증셋에 r(x)로 H1 예측과 v28을 블렌딩.

### Single-row inference
x* → 메타피처 추출 → r(x*) 계산 → H1 예측과 v28 예측 블렌딩. 다른 행 불필요.

### DACON / leakage safety
r(X)는 **훈련 매칭행의 leave-one-out 오차**로만 학습 — 검증/테스트 데이터를 전혀 보지 않음. x*는 자기 메타피처만 r에 입력.

### 예상 효과
- 2023 ΔBSS: H1 대비 **+0 ~ +2**(H1의 다운사이드를 줄이는 보험 성격)
- 2024 ΔBSS: **+0 ~ +2**
- 2025 ΔBSS: 유사, **독립적 upside보다는 H1/H2의 리스크 완화가 주목적**(신뢰도: 중간)

### +5 BSS가 가능한 구조적 이유
단독으로는 +5급 상방을 기대하기 어렵다(H1/H2에 대한 wrapper 성격) — 이 항목에서 솔직히 인정: **이 가설 자체보다 H1과 결합했을 때의 하방리스크 감소가 핵심 가치**이며, 포트폴리오 내에서 "단독 breakthrough 후보"라기보다 "breakthrough 후보(H1)의 안전장치"로 자리매김하는 것이 정직한 평가.

### 이 가설을 가장 강하게 반박하는 기존 결과
`TM-confidence-filtered-DEPLOYABLE`의 no-op 확인(0.9 threshold가 99.3% 커버 유지) — crude threshold 게이팅이 실질적 필터링 효과가 거의 없었다는 선례. 이번 제안의 r(X)가 진짜로 판별력 있는 신뢰도를 학습하지 못하면 같은 운명.

### 실패한다면 무엇을 의미하는가
"어떤 행에서 Trackman기반 추정이 잘 맞는지"를 미리 알 방법이 없다는 뜻 — 즉 recoverability 자체가 X로 예측 불가능한 무작위적 성질이라는 결론.

### 가장 싼 falsification test
r(X)를 학습하기 전에, 매칭 훈련행에서 leave-one-out 오차가 (매칭이력크기, pn_max) 같은 메타피처와 **애초에 상관이 있는지** 먼저 확인(pandas corr, 수분). 상관이 거의 0이면 r(X) 학습 자체가 무의미하므로 즉시 기각.

### Full validation
H1과 결합해 2023/2024 walk-forward, alpha 및 gate threshold 동시 스윕.

### 기대가치: **63**

---

## Hypothesis 4 — Hierarchical Pitch-Type Mixture-of-Experts State Library

### 핵심 연구 질문
Z→Y 관계 자체가 구종별로 이질적이라면(패스트볼의 회전수와 브레이킹볼의 회전수가 성공에 기여하는 방식이 다르다면), 구종별로 **별도의 oracle 반응함수**를 두고, 검색 라이브러리도 투수 자신→유사투수군→리그 순으로 **계층적 백오프**하는 것이 단일 g + 단일 검색범위보다 나은가?

### 핵심 아이디어
H1의 g를 구종그룹별(fastball/breaking/offspeed) 3개의 별도 소형 oracle `g_k(X,Z)`로 분리 학습하고, 검색 라이브러리도 "이 투수의 이 구종 이력" → (부족시) "유사투수군의 이 구종 이력" → (부족시) "리그 전체 이 구종 이력" 순으로 계층적으로 백오프한다. 최종적으로 pn_*(기대구종확률, 이미 검증된 안전 피처)로 구종 간 mixture:

### 2025 test 한 행이 들어왔을 때 정확히 무엇을 하는가
1. x*의 pn_fastball/breaking/offspeed(기대구종확률) 확인.
2. 각 구종 k에 대해: 투수 자신의 k-구종 Trackman 이력 조회 → 부족(예: <10개)하면 유사투수군(pitcher_hand×experience_bucket×pitchmix유형) 풀로 백오프 → 그마저 부족하면 리그 k-구종 풀.
3. 그 풀에서 검색된 Z_j들을 g_k(x*, Z_j)에 통과, 가중평균 → 구종별 조건부 확률 `p_k(x*)`.
4. `P(Y=1|x*) = Σ_k pn_k(x*) · p_k(x*)`.

### 수학적 formulation
`P(Y|X) = Σ_k P(K=k|X) · [Σ_j w_j(X,k) g_k(X,Z_j)]`, `P(K=k|X)=pn_k(X)`(기존 검증된 피처), `g_k`는 구종별 별도 oracle.

### 왜 historical Trackman이 도움이 되는가
H1과 동일하되, **구종별로 다른 물리-성공 반응함수**를 명시적으로 분리함으로써 fastball 전용 신호와 breaking-ball 전용 신호가 서로 희석되지 않게 한다.

### 왜 기존 v28이 이것을 스스로 학습하기 어려운가
v28은 애초에 Z 자체가 없으니 구종별 Z-Y 반응함수 자체를 학습할 기회가 없다(H1과 동일 논리). 추가로, 검색 백오프 계층구조는 CatBoost의 단일 트리앙상블이 표현할 수 있는 형태가 아니다(이건 알고리즘 레벨이 아니라 **파이프라인 레벨**의 계층적 fallback 로직).

### 기존 Trackman 실험에서 나오는 근거
① `TM-pitchtype-var-DEPLOYABLE`(구종별 분리+표준편차, +0.93/+2.82, plain(+0.36/+5.26)보다 소폭 개선): 구종분리가 방향성 있게 도움 된다는 최초 증거 — 단 여전히 **요약피처**였다. ② `TM-team-category-DEPLOYABLE`(팀/카테고리 집계, 커버리지 100%, 여전히 노이즈): 계층적 백오프의 "집계레벨을 넓혀 커버리지 확보"라는 부분은 이미 시도됐으나 이 역시 여전히 **점추정 집계**였다. ③ `HIER-exp_ctrl_v2`(구종×count×hand 계층적 성공률, 강한shrinkage): 계층적 구조 자체는 이 프로젝트에서 이미 익숙한 패턴(exp_ctrl 계열)이나 Trackman에는 적용된 적 없음.

### 가장 가까운 기존 실험
`TM-pitchtype-var-DEPLOYABLE`(구종분리, 요약방식), `TM-team-category-DEPLOYABLE`(집계레벨 백오프, 요약방식).

### 기존 실험과 본질적으로 다른 이유
둘 다 "구종별/집계레벨별로 **평균값 피처**를 만들어 CatBoost에 투입"했다. 이 제안은 (a) 구종별로 **다른 반응함수 g_k**를 두는 mixture-of-experts이고 (b) 백오프는 **검색 대상 풀**에 적용되지 **최종 예측값의 사전 평균**에 적용되지 않는다(항상 g_k를 거친 뒤 마진화) — H1과 동일한 "point→marginalization" 차이에 더해 "single g→mixture of g_k"라는 추가 구조 차이.

### 필요한 training data
H1과 동일 + pitch_type_group 라벨(이미 존재), 유사투수군 정의용 pitcher_hand/experience_bucket/pitchmix유형(이미 존재).

### Training procedure
1. 구종그룹별로 매칭 서브셋을 나눠 3개의 g_k(m105+trackman8, 구종별 서브셋) 훈련.
2. 계층적 검색 라이브러리(투수→유사군→리그, 구종별) 구축.
3. 검증셋에 inference flow 적용, 신규 멤버로 v28 편입.

### Single-row inference
H1과 동일 절차를 구종별로 반복 후 pn_*로 가중합. 다른 행 불필요.

### DACON / leakage safety
H1과 동일 — 전부 훈련데이터 기반 고정 라이브러리/모델, x*는 자기 피처만 사용.

### 예상 효과
- 2023 ΔBSS: **0 ~ +9**
- 2024 ΔBSS: **-1 ~ +6**
- 2025 ΔBSS: 유사(신뢰도: 낮음-중간, H1보다 구조가 복잡해 과적합 리스크 다소 큼)

### +5 BSS가 가능한 구조적 이유
`TM-pitchtype-var`가 plain보다 구종분리만으로도 개선방향을 보였다는 점(비록 소폭)은, 구종간 이질성이 실재함을 시사한다. H1의 마진화 이득에 이 이질성 분리가 더해지면 상호보완적으로 더 큰 이득 가능성이 있다 — 단, 확실한 근거라기보다 방향성 정도.

### 이 가설을 가장 강하게 반박하는 기존 결과
`TM-pitchtype-var-DEPLOYABLE`의 개선폭 자체가 plain 대비 매우 작았다(+0.93 vs +0.36, 차이 0.57) — 구종분리가 주는 한계이득이 크지 않을 수 있다는 직접 증거. H1이 실패하면 이 가설은 그보다 더 복잡한 구조라 실패 가능성이 더 높음(구조적으로 H1에 종속적).

### 실패한다면 무엇을 의미하는가
구종간 Z-Y 반응함수 이질성이 실질적 이득을 낼 만큼 크지 않다는 뜻 — H1의 단일-g 버전으로 충분하다는(혹은 H1 자체가 실패했다면 이것도 자동 실패라는) 결론.

### 가장 싼 falsification test
구종그룹별로 별도 g_k를 (신규 학습 없이) `TM-real8` 실험의 기존 산출물에서 SHAP/계수 비교만으로, 물리량-Y 관계가 구종별로 **실제로 다른 방향/크기**를 보이는지 확인. 차이가 미미하면 mixture-of-experts 구조 자체가 불필요하므로 기각하고 H1(단일 g)만 진행.

### Full validation
H1이 먼저 통과·검증된 이후에만 진행(구조적으로 H1의 확장이므로 선행의존).

### 기대가치: **66**

---

## 2. 비교 프레임 (모든 가설 공통)

**Baseline**: `P(Y|X)` — v28, Trackman 정보 전혀 없음.
**Point reconstruction**: `P(Y|X, E[Z|X])` — 지금까지의 모든 배포가능판(plain/pitchtype-var/confidence-filtered/halflife/z-score/trend-recency/team-category/kNN-borrow/task-weighted/quantile-ensemble/autoencoder 전부 이 범주. quantile-ensemble조차 "3개의 점추정"일 뿐 진짜 분포 통합이 아님).
**Proposed (H1)**: `E_Z[g(X,Z)|X] ≈ Σ_j w_j(X) g(X,Z_j)` — g가 비선형이면 `f(E[Z|X]) ≠ E[f(Z)|X]`이므로, 특히 **투수 개인 내 물리량 분산이 클 때** point reconstruction은 g의 곡률(curvature)로 인한 정보를 체계적으로 버린다. 10개 이상의 서로 다른 요약방식이 전부 같은 노이즈 수준에 수렴했다는 사실 자체가 "요약의 정교함"이 병목이 아니라 "요약이라는 연산 자체"가 병목이라는 정황증거이며, 이는 point reconstruction 계열의 근본적 한계(Jensen's gap)와 정확히 일치하는 패턴이다.

---

## 3. Meta-analysis

### 1. Trackman oracle +35~45 BSS의 정체 (100% 배분)

| 요소 | 배분 | 근거 |
|---|---|---|
| Persistent pitcher skill(투수 고유 물리특성) | **12%** | `TM-causal-prior-season`(시즌평균, 순수 persistent 추정)이 오라클의 1~12%만 회수(2024 +0.36/34.37≈1%, 2023 +5.26/43.49≈12%) — 이 수치가 곧 persistent 성분의 상한선에 가까움 |
| Pitch-type component(구종별 물리특성 차이) | **13%** | `TM-pitchtype-var`가 plain보다 소폭 개선(+0.93 vs +0.36, 2024) — 구종분리로 추가 회수된 부분을 pitch-type 고유성분으로 귀속 |
| Recent physical state(최근 트렌드/변화) | **5%** | `TM-trend-recency`가 유일하게 R까지 음수(-0.57/-0.38) — 추세성분을 명시적으로 잡으려 하면 오히려 노이즈가 늘어남, 실질적 회수가능 성분이 작거나 거의 없음을 시사 |
| Game-day state(그날 컨디션) | **10%** | 직접 측정한 실험은 없으나, `TM-matchquality-composite`(그날 매칭품질 지수, 2023 F -64.67 큰 변동)의 불안정성이 게임데이별 변동성이 실재함을 방증. 단, "그날 상태"는 2025에도 원리적으로 사전 알 수 없는 종류라 회수 대상에서 사실상 제외해야 함 |
| Pitch-level 순간 실현치(사실상 irreducible) | **60%** | 위 4개 성분의 합(40%)을 제외한 나머지. Partial correlation이 raw와 거의 동일하다는 사실(기존 피처로 설명 안 되는 "새 정보")과, 어떤 요약방식으로도 회수 안 된다는 사실을 종합하면 대부분이 이 범주 |

### 2. Recoverable upper bound (2025 Trackman 없이, historical만으로)

| 시나리오 | 회수율 | 예상 ΔBSS(오라클 +34~43 기준) |
|---|---|---|
| **Pessimistic** | 5~10% | **+2 ~ +4** — point-collapse가 병목이 아니었고, 대부분이 진짜 pitch-level 무작위성이라면 |
| **Base** | 15~25% | **+5 ~ +10** — H1의 마진화가 persistent+pitch-type 성분(합 25%)의 상당부분을 Jensen-gap 없이 제대로 포착한다면 |
| **Optimistic** | 30~40% | **+12 ~ +17** — 마진화가 game-day 성분 일부까지 (유사 상황의 분포로) 간접 포착하고, 검색 라이브러리의 계층적 백오프가 커버리지 문제까지 해소한다면 |

### 3. 지금까지 Trackman 실험이 실패한 가장 큰 이유

**Point-estimate collapse**를 선택한다.

**논증**: 실패 후보는 여럿 있다 — wrong aggregation(집계방식이 틀림), missing state(놓친 상태변수), irreducible randomness(원천적으로 예측불가) 등. 그러나 결정적 증거는 **"aggregation 방식을 10가지 이상 완전히 다르게 바꿔도 결과가 항상 같은 노이즈 수준(+0.1~+2.5)으로 수렴했다"**는 사실이다. mean, std, min/max, halflife가중, z-score, confidence필터, trend, matchquality, kNN, 오토인코더(딥러닝), quantile — representation이 이렇게까지 다양한데 결과가 이렇게까지 균일하게 수렴하는 건, "어떤 특정 aggregation이 틀렸다"는 가설로는 설명이 안 된다. 오히려 **"Z를 어떤 방식으로든 하나의 점(혹은 소수의 점)으로 축약해서 X와 나란히 CatBoost에 넣는다"는 공통 연산 구조 자체**가 병목이라는 게 가장 economical한 설명이다. `wrong reconstruction target`도 후보가 될 수 있으나, `TM-recon_quality_audit`에서 재구성 자체의 품질(r=0.33~0.50)은 나쁘지 않았다는 사실이 이를 약화시킨다 — 타겟을 잘 재구성해도(품질 문제 아님) 실블렌드에서 죽었다는 게(`TM-recon5`, -8.33) "재구성 자체가 아니라 그 재구성값을 쓰는 방식"이 문제임을 가리킨다. `irreducible randomness`도 진짜 원인의 일부(Meta-analysis §1의 60%)겠지만, 그것만으로는 "10가지 방법이 전부 똑같이 수렴"하는 **균일성**을 설명 못한다 — irreducible noise가 지배적이라면 방법들 사이에 크든 작든 약간의 편차라도 있어야 정상인데, 실제로는 거의 다 노이즈 밴드 안에 몰려있다. Point-estimate collapse는 "모든 방법이 결국 같은 연산(요약 후 삽입)을 하므로 같은 실패모드를 공유한다"는 걸 자연스럽게 설명한다.

### 4. 가장 큰 breakthrough 후보 단 하나

**Hypothesis 1 (Retrieval-Marginalized Oracle Response)** 을 선택한다.

- Trackman oracle과 가장 직접적으로 연결됨: 이미 검증된 `TM-real8`의 g를 **그대로 재사용**하므로, oracle 신호가 실재한다는 근거를 곧바로 상속받는다(신규 모델의 품질 리스크가 없음).
- 2025 single row에서 실행 가능: 검색·가중치·g통과 전부 훈련시 고정된 자료구조/모델만으로 완결.
- 기존 실패와 정말 다름: 유일하게 "요약 후 삽입"이 아니라 "검색 후 marginalize"라는 다른 연산 그래프를 쓴다 — §3의 진단(point-estimate collapse)에 정확히 대응하는 해법.
- +5 BSS upside: Meta-analysis §2 base 시나리오(+5~+10)가 정확히 이 가설의 기대치와 일치.
- 싸게 반증 가능: leave-one-out 훈련데이터 비교만으로 CatBoost 재학습 없이 수십분 내 1차 결론 가능.

H4(계층적 MoE)가 이론적으로 더 정교하지만 H1에 구조적으로 종속되므로(H1이 실패하면 자동실패) 우선순위가 낮고, H2/H3는 각각 "wrapper/보험" 성격이 강해 단독 breakthrough로는 H1보다 약함.

### 5. 다음 3개 실험 순서

| 순서 | 실험 | 정확한 목적 | compute | 구현난이도 | 실패시 정보가치 | 성공시 upside | 선행의존성 | kill criterion |
|---|---|---|---|---|---|---|---|---|
| 1 | **H1 falsification** | leave-one-out으로 마진화 추정이 g(x,z_true)에 실제로 더 가까워지는지 확인 | 매우낮음(수십분, 신규학습없음) | 낮음 | 매우높음(Jensen-gap가설 자체를 검증) | - | 없음 | 마진화 오차가 point-collapse 오차보다 유의미하게 작지 않으면 즉시 중단 |
| 2 | **H1 full validation** | falsification 통과시 실제 v28 편입 real-blend 검증 | 중간(라이브러리구축+2023/2024 4시드) | 중간 | 높음(트랙맨 방향 최종결론) | +5~+10급 | H1 falsification 통과 | 4시드 평균이 양쪽 폴드 모두 노이즈밴드(±2) 안이면 기각 |
| 3 | **H4(H1 통과시) 또는 H2(H1 실패시)** | H1 통과시: 구종별 mixture로 추가이득 탐색 / H1 실패시: 대안 메커니즘(outcome-aware latent) 탐색 | 중간 | 중간 | 중간 | H1 대비 추가 +2~+5 또는 대안경로 확보 | H1 결과 | H1 대비 순증분이 노이즈밴드 안이면 H1 단독안 채택 |

---

## 4. Devil's Advocate 자가검증

- **"기존 kNN Trackman borrowing을 이름만 바꾼 것 아닌가?"** — 아니다. kNN-borrow는 `f(E[Z|X])`(이웃 Z 평균 → 새 모델), H1은 `E[f(Z)|X]`(이웃 Z 각각을 이미 검증된 g에 통과 후 평균). 계산그래프가 다르고, g를 **재사용**하지 **재학습하지 않는다**는 점도 다르다.
- **"historical Trackman 평균을 복잡하게 포장한 것 아닌가?"** — 평균 연산 자체는 마지막에 있지만, **무엇을 평균내는지**가 다르다(Z가 아니라 g(X,Z)를 평균). 이 차이가 실질적이려면 g가 비선형이어야 하는데, `TM-real8`의 partial correlation ≈ raw correlation 결과가 g의 비자명한(기존 정보로 설명 안 되는) 비선형 반응을 방증한다.
- **"결국 current Trackman을 예측하려는 기존 reconstruction과 같은 것 아닌가?"** — 아니다. reconstruction(`TM-recon5` 등)은 Z_hat 하나를 만들어 **CatBoost가 그 값을 새 피처로 다시 배우게** 한다. H1은 Z를 전혀 예측하지 않고, 검증된 g를 여러 후보 Z에 대해 평가한 값들의 가중평균만 계산한다 — Z를 "맞히려는" 시도 자체가 없다.
- **"기존 quantile Trackman이 실패했는데 왜 이건 다른가?"** — quantile-ensemble은 3개의 점(10/50/90%)을 **피처로** CatBoost에 넘겼다(그래서 여전히 f(quantiles) 형태). H1은 다수의 실측 관측치를 g에 개별 통과시켜 사후평균한다 — quantile-ensemble이 "분포를 요약한 3개 값"이라면 H1은 "분포를 g라는 렌즈로 본 기댓값"이다.
- **"response distillation이 실패했는데 왜 teacher를 또 사용하는가?"** — response distillation(v2/v3)은 teacher의 **소프트 라벨**(하나의 확률값)을 학생 타겟에 섞었다 — 이 역시 point-collapse의 한 형태(teacher 예측을 하나의 수로 뭉갬). H1은 teacher(g) 자체를 **여러 Z 후보에 대해 반복 평가**하는 용도로만 쓰고, 그 평균을 별도 다양성 멤버로 blend한다 — teacher를 student 타겟으로 흡수시키지 않는다는 점이 다르다.
- **"current-pitch Trackman에 존재하는 정보가 X에서 fundamentally unpredictable하면 이 방법도 불가능하지 않은가?"** — 맞다, 이는 진짜 리스크다. Meta-analysis §1에서 60%를 irreducible로 배분한 것도 이를 인정한 것. 다만 H1은 "Z 자체를 예측"하지 않고 "Z의 **분포**"만 알면 되므로, Z 개별값이 unpredictable해도 **분포가 알려져 있다면** 여전히 유효하다 — 개별 주사위 눈은 예측불가해도 기댓값 계산은 가능한 것과 같은 논리. 완전히 무작위(균등분포로 수렴)라면 마진화값이 v28로 수렴할 뿐 손해는 크지 않다(하방 제한적).
- **"2025 row 하나만 입력해도 정말 prediction 가능한가? 다른 test row에 의존하지 않는가?"** — 그렇다. 라이브러리·g·가중치커널 전부 훈련시 고정, x*는 자기 pitcher_id/pn_*/count_state만 사용.
- **"성공한다고 해도 왜 +0.5가 아니라 +5가 가능한가?"** — Meta-analysis §2 base 시나리오 논증 참조. 단, 이는 **가능성**이지 보장이 아니며, falsification test(순서 1번)에서 leave-one-out 오차 감소폭이 작으면 이 상방기대를 즉시 하향조정해야 한다 — 이 점을 솔직히 명시한다.
