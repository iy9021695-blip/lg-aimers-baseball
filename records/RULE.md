# LG Aimers 9기 야구 제구 성공 확률 예측 대회

## AI Agent 코드 작성·실행·검증 규칙

> **목적:** 에이전트가 모델 개발, 피처 생성, 검증, 추론 코드 작성 및 제출 파일 제작 과정에서 반드시 준수해야 하는 규칙을 정의한다.

---

# 1. 최우선 원칙

## Rule 1 — 미래 정보 절대 사용 금지

모든 예측은 **해당 투구가 발생하기 직전 시점에 알 수 있었던 정보만 사용**해야 한다.

### 허용

* 현재 투구 직전의 볼카운트
* 현재 이닝 / 아웃카운트
* 주자 상황
* 타자 정보
* 투수 정보
* 현재 경기에서 지금까지 발생한 투구 이력
* 현재 타석에서 이전에 발생한 투구 이력
* 과거 경기의 데이터
* 과거 시즌의 Trackman 데이터
* 해당 시점 이전에 존재하는 선수 통계

### 금지

* 현재 투구 이후의 정보
* 현재 타석 이후의 정보
* 현재 경기 종료 후 생성되는 통계
* 테스트 행의 정답을 직·간접적으로 이용하는 것
* 미래 경기의 데이터
* 같은 행의 Target을 feature 생성 과정에 이용하는 것
* 전체 데이터에서 계산한 통계가 현재 행의 미래 데이터를 포함하는 경우
* Test 데이터의 미래 투구를 이용하여 과거 Test 투구의 feature를 만드는 것

### 핵심 기준

> **"이 feature를 실제 경기에서 이 투구가 던져지기 직전에 알 수 있었는가?"**

대답이 `아니오`라면 해당 feature는 사용하지 않는다.

---

# 2. 시간 순서(Time Causality) 원칙

모든 feature engineering은 반드시 **시간 순서**를 보존해야 한다.

예를 들어 투구가 다음과 같이 존재한다고 가정한다.

```text
Pitch 1
Pitch 2
Pitch 3
Pitch 4
```

Pitch 3을 예측할 때 사용할 수 있는 것은:

```text
Pitch 1
Pitch 2
```

뿐이다.

다음은 사용할 수 없다.

```text
Pitch 4
Pitch 3의 결과
Pitch 4 이후 생성된 통계
```

---

# 3. 누적 통계 생성 규칙

현재 투구의 성능을 평가하는 feature를 만들 때는 반드시 `shift(1)` 또는 이에 준하는 방식으로 **현재 행을 제외**해야 한다.

### 잘못된 예

```python
df["pitcher_mean"] = (
    df.groupby("pitcher_id")["control_success"]
      .transform("mean")
)
```

이 방식은 현재 Target을 포함할 수 있으므로 금지한다.

### 허용되는 형태

```python
df["pitcher_prev_mean"] = (
    df.groupby("pitcher_id")["control_success"]
      .transform(lambda x: x.shift(1).expanding().mean())
)
```

단, 그룹 내부의 정렬 순서가 실제 시간 순서인지 반드시 먼저 검증한다.

---

# 4. 데이터 정렬 규칙

누적 feature를 만들기 전에 반드시 데이터의 시간 순서를 확인한다.

정렬 기준은 가능한 경우 다음과 같은 실제 경기 진행 순서를 사용한다.

```text
season
game_id
inning
at_bat / plate appearance order
pitch sequence
```

단순히 dataframe의 현재 행 순서를 실제 시간 순서라고 가정하지 않는다.

---

# 5. Train / Validation 분할 규칙

## 기본 원칙

랜덤 분할보다 **시간 기반 검증(Time-based Validation)** 을 우선한다.

가능한 경우:

```text
과거 시즌 → Train
이후 시즌 → Validation
더 이후 시즌 → Test
```

형태를 사용한다.

예:

```text
2019 ~ 2021 → Train
2022 → Validation
2023 → Validation
2024 → 최종 평가
```

실제 데이터 구조에 맞춰 조정한다.

---

# 6. Walk-Forward Validation

모델 성능을 평가할 때 가능한 경우 다음 구조를 우선한다.

```text
Fold 1
Train: 과거 데이터
Valid: 다음 시점 데이터

Fold 2
Train: Fold 1 + 이후 데이터
Valid: 그 다음 시점 데이터

Fold 3
Train: 더 많은 과거 데이터
Valid: 그 다음 시점 데이터
```

목적은 실제 대회 테스트 환경과 최대한 유사한 일반화 성능을 측정하는 것이다.

---

# 7. Test 데이터 처리 규칙

## 가장 중요한 규칙

### Test의 Target은 절대로 사용하지 않는다.

Test 데이터에서는:

```text
control_success
```

를 알 수 없다고 가정한다.

Test 데이터의 각 행을 독립적인 미래 시점의 투구라고 생각하고 처리한다.

---

# 8. Test 행간 정보 사용 규칙

Test 행 사이의 **과거 정보**를 사용할 수 있는지 여부는 반드시 시간 순서를 확인한 뒤 결정한다.

### 허용 가능

Test 데이터가 실제 시간 순서로 정렬되어 있고,

```text
Test Pitch 1
Test Pitch 2
Test Pitch 3
```

에서 Pitch 3의 feature를 만들 때 **Pitch 1, Pitch 2에서 관측 가능한 비-타겟 정보**를 사용하는 것.

### 금지

Test 전체를 한꺼번에 사용하여 미래 정보를 포함한 통계를 계산하는 것.

예:

```python
test.groupby("pitcher_id")["some_feature"].mean()
```

이 통계가 미래 Test 투구를 포함한다면 사용하지 않는다.

---

# 9. Trackman 데이터 사용 규칙

Trackman은 **2019~2024 과거 투구 특성을 참고할 수 있는 보조 데이터**이다.

Trackman 데이터를 사용할 경우 반드시 다음을 확인한다.

### 확인사항

1. 해당 Trackman 정보가 예측 시점 이전의 데이터인가?
2. 현재 테스트 투구의 결과를 직·간접적으로 포함하지 않는가?
3. 동일 선수의 미래 경기 정보가 섞이지 않았는가?
4. 집계 과정에서 미래 행이 포함되지 않았는가?
5. Target과 동일한 정보를 우회적으로 복원하고 있지 않은가?

Trackman 데이터를 이용한 historical reconstruction은 허용할 수 있지만, **현재 테스트 행의 정답을 복원하는 방향으로 사용해서는 안 된다.**

---

# 10. Feature Engineering 규칙

새로운 feature를 만들 때마다 다음 질문을 반드시 검증한다.

```text
Q1. 이 feature는 언제 생성 가능한가?
Q2. 현재 투구 이전에 존재하는 정보인가?
Q3. 현재 투구의 Target을 포함하고 있지 않은가?
Q4. 미래 투구 정보를 포함하지 않는가?
Q5. Test 데이터에 적용할 때 동일한 방식으로 계산 가능한가?
```

하나라도 불확실하면 feature를 사용하지 말고 먼저 검증한다.

---

# 11. Target Encoding 규칙

Target Encoding은 강력하지만 데이터 누수가 발생하기 매우 쉽다.

### 금지

전체 Train 데이터를 사용하여 Target Encoding을 만들고 같은 데이터에 그대로 적용하는 방식.

### 허용

* Out-of-Fold Target Encoding
* 과거 데이터만 이용한 Online / Expanding Encoding
* 시간 순서를 보존한 Causal Encoding

예:

```text
현재 투구 이전까지 해당 투수의 평균 제구 성공률
```

은 가능하다.

---

# 12. 확률 예측 원칙

이 대회의 평가 지표는 **Brier Score 기반 Brier Skill Score**이다.

따라서 단순히 `0/1`을 출력하는 분류기가 아니라 **잘 보정된 확률(probability)** 을 출력해야 한다.

```text
0
```

또는

```text
1
```

만 출력하는 방식은 피한다.

모델의 출력 확률을 그대로 사용할지, calibration을 적용할지 검증한다.

---

# 13. Calibration 규칙

가능한 경우 다음 방법을 검토한다.

```text
Platt Scaling
Isotonic Regression
Temperature Scaling
Beta Calibration
```

단, calibration 모델 역시 반드시 **Validation 데이터에서 독립적으로 평가**해야 한다.

Validation 데이터를 이용하여 tuning한 후 다시 같은 데이터에서 최종 성능을 평가하여서는 안 된다.

---

# 14. 앙상블 규칙

앙상블은 권장할 수 있으나 복잡성을 무조건 늘리지 않는다.

가능한 후보:

```text
LightGBM
XGBoost
CatBoost
HistGradientBoosting
Random Forest / ExtraTrees
Neural Network
Tabular Transformer
```

앙상블은 단순 평균부터 시작한다.

```python
pred = (
    pred_model_1
    + pred_model_2
    + pred_model_3
) / 3
```

그 다음 필요한 경우 가중 평균을 검증한다.

---

# 15. 모델 선택 규칙

모델을 추가할 때 반드시 다음을 확인한다.

```text
Validation Brier Score 개선 여부
Validation Brier Skill Score 개선 여부
여러 연도에서 일관된 개선 여부
추론 속도
메모리 사용량
코드 복잡도
```

단일 Validation에서만 성능이 크게 상승하는 모델은 과적합 가능성을 의심한다.

---

# 16. 실험 기록 규칙

모델 실험마다 최소한 다음을 기록한다.

```text
Experiment ID
Model
Features
Validation Period
Brier Score
Brier Skill Score
Calibration 여부
Inference Time
Memory Usage
```

예:

```text
EXP-017
CatBoost
Base + Pitch History + Count + Runner State
Validation: 2023
Brier: 0.1821
BSS: ...
Calibration: Platt
Inference: 42 sec
```

---

# 17. 베이스라인 비교 규칙

새로운 모델을 만들 때 반드시 베이스라인과 비교한다.

비교 대상:

```text
1. 평균 제구율
2. 단순 통계 모델
3. 단일 머신러닝 모델
4. 개선 모델
5. 앙상블
6. Calibration 적용 모델
```

각 실험은 반드시 **Brier Score 기준**으로 비교한다.

Accuracy만 보고 모델을 선택하지 않는다.

---

# 18. 데이터 누수 검사 규칙

모델 학습 전에 반드시 다음 검사를 수행한다.

### 검사 대상

```text
Target leakage
Time leakage
Train/Validation leakage
Test leakage
Duplicate leakage
Group leakage
Target encoding leakage
Aggregated statistic leakage
Future season leakage
```

가능한 경우 각 feature에 대해 데이터 생성 기준 시점을 확인한다.

---

# 19. 코드 실행 원칙

코드를 수정한 후에는 반드시 단계적으로 실행한다.

```text
1. Import Test
2. Data Loading Test
3. Feature Engineering Test
4. Train Test
5. Validation Test
6. Prediction Test
7. Submission Generation Test
8. Full Inference Test
```

한 번에 전체 파이프라인을 실행하지 말고 오류 발생 지점을 빠르게 확인할 수 있도록 단계적으로 검증한다.

---

# 20. 메모리 규칙

평가 서버:

```text
CPU RAM: 28 GB
GPU VRAM: 22.4 GiB
CPU: 6 vCPU
GPU: NVIDIA L4
```

따라서 메모리를 무분별하게 사용하는 코드를 작성하지 않는다.

### 금지 또는 주의

* 불필요한 dataframe 복사
* 동일한 대형 dataframe 다중 보관
* 불필요하게 object dtype 사용
* 대규모 one-hot encoding
* 불필요한 전체 matrix materialization
* GPU 메모리 누수

가능한 경우:

```python
float32
int32
category
```

등을 활용한다.

---

# 21. 추론 시간 규칙

전체 테스트:

```text
245,789 samples
```

추론 제한:

```text
≤ 10분
```

따라서 최종 제출 전에 반드시 전체 추론 시간을 측정한다.

### 목표

가능하면:

```text
< 5분
```

수준을 목표로 하여 안전 여유를 확보한다.

---

# 22. 추론 최적화 규칙

다음 원칙을 우선한다.

```text
Vectorized Pandas
NumPy
Batch inference
GPU batch inference
병렬화
불필요한 반복문 제거
```

245,789개 행에 대해 Python `for` loop를 반복 수행하는 방식은 가능하면 피한다.

---

# 23. Submission 코드 규칙

최종 제출 파일 구조는 반드시 다음과 같아야 한다.

```text
submit.zip
├── model/
│   └── model.pt
├── script.py
└── requirements.txt
```

**추가 최상위 폴더를 만들지 않는다.**

잘못된 예:

```text
submit.zip
└── my_project/
    ├── model/
    ├── script.py
    └── requirements.txt
```

---

# 24. 평가 서버 파일 경로 규칙

평가 환경에서는 다음 구조가 제공된다.

```text
data/
output/
```

`script.py`는 반드시:

```text
data/
```

에서 데이터를 읽고

```text
output/submission.csv
```

를 생성해야 한다.

---

# 25. Submission.csv 생성 규칙

최종 코드 실행 시 반드시:

```text
output/submission.csv
```

파일이 생성되어야 한다.

생성 후 다음을 자동 검증한다.

```text
파일 존재 여부
행 개수
컬럼 이름
행 순서
NaN 존재 여부
inf 존재 여부
확률 범위
```

확률은 반드시:

```text
0 ≤ p ≤ 1
```

이어야 한다.

필요하면:

```python
pred = np.clip(pred, 0, 1)
```

을 적용한다.

---

# 26. requirements.txt 규칙

평가 서버에는 이미 다음 주요 라이브러리가 설치되어 있다.

```text
torch==2.7.1+cu128
pandas==2.0.3
numpy==1.26.4
scipy==1.15.3
scikit-learn==1.8.0
joblib==1.5.3
threadpoolctl==3.6.0
transformers==4.46.3
accelerate==1.9.0
sentencepiece==0.1.99
tqdm==4.66.4
pyyaml==6.0.1
```

이미 설치된 패키지는 불필요하게 requirements.txt에 다시 넣지 않는다.

특히 버전 충돌 가능성을 확인한다.

---

# 27. 인터넷 사용 금지

평가 환경은 인터넷 연결이 불가능하다.

따라서 제출 코드에서 절대로 다음을 수행하지 않는다.

```text
pip install 실행 중 추가 다운로드
HuggingFace 모델 다운로드
API 호출
웹 요청
외부 파일 다운로드
외부 Git repository clone
외부 데이터 요청
```

모델 파일과 필요한 자원은 반드시 `submit.zip` 내부에 포함되어 있어야 한다.

---

# 28. 모델 파일 규칙

최종 제출에 필요한 모델은:

```text
model/
```

내부에 저장한다.

모델 로딩 시 절대 외부 인터넷에서 다운로드하지 않는다.

예:

```python
model = torch.load(
    "model/model.pt",
    map_location="cpu"
)
```

경로는 현재 작업 디렉토리를 기준으로 안전하게 처리한다.

---

# 29. 상대 경로 사용

절대 경로를 사용하지 않는다.

잘못된 예:

```python
"C:/Users/user/Desktop/project/model/model.pt"
```

허용:

```python
"model/model.pt"
"data/test.csv"
"output/submission.csv"
```

---

# 30. GPU 사용 규칙

GPU를 사용하는 모델은 반드시 다음을 확인한다.

```text
CUDA 사용 가능 여부
GPU memory 사용량
batch size
CPU → GPU 이동 시간
모델 초기화 시간
추론 속도
```

GPU가 오히려 느린 경우에는 CPU 추론도 비교한다.

---

# 31. 최종 제출 전 로컬 검증

제출 전에 반드시 실제 제출 환경과 최대한 동일한 구조로 테스트한다.

권장 구조:

```text
test_submit/
├── data/
├── model/
├── output/
├── script.py
└── requirements.txt
```

그리고:

```bash
python script.py
```

를 실행하여 오류 없이 완료되는지 확인한다.

---

# 32. 최종 Submission Checklist

에이전트는 제출 직전에 아래 항목을 모두 확인해야 한다.

* [ ] 미래 정보를 사용하지 않았는가?
* [ ] Target leakage가 없는가?
* [ ] Validation leakage가 없는가?
* [ ] Test Target을 사용하지 않았는가?
* [ ] 모든 누적 통계가 시간 순서를 지키는가?
* [ ] Trackman 데이터가 미래 정보를 포함하지 않는가?
* [ ] Brier Score 기준으로 모델을 평가했는가?
* [ ] 확률 calibration을 검증했는가?
* [ ] 예측값이 `0~1` 범위인가?
* [ ] Test 행 수와 submission 행 수가 동일한가?
* [ ] `submission.csv`가 정상 생성되는가?
* [ ] `script.py`가 독립적으로 실행되는가?
* [ ] 외부 인터넷 연결이 필요하지 않은가?
* [ ] 필요한 모델이 `model/` 안에 존재하는가?
* [ ] requirements.txt에 버전 충돌이 없는가?
* [ ] submit.zip 내부에 불필요한 최상위 폴더가 없는가?
* [ ] 전체 추론 시간이 10분 이내인가?
* [ ] RAM 28GB 이내인가?
* [ ] GPU VRAM 22.4GiB 이내인가?

---

# 33. 에이전트의 행동 우선순위

에이전트는 모델 성능을 올리는 것보다 다음 순서를 우선한다.

```text
1. 제출 가능성
2. 데이터 누수 방지
3. 시간 순서 보존
4. 재현 가능한 검증
5. Brier Score 개선
6. Calibration 개선
7. 앙상블
8. 복잡한 모델 추가
```

성능이 조금 더 높더라도 누수 가능성이 있거나 제출 환경에서 재현되지 않는 방법은 사용하지 않는다.

---

# 34. 코드 수정 시 필수 보고

에이전트가 기존 코드를 수정할 때는 다음을 명확하게 기록한다.

```text
[변경 내용]
무엇을 변경했는가?

[변경 이유]
왜 변경했는가?

[검증 방법]
어떤 Validation으로 확인했는가?

[성능 변화]
Brier Score가 어떻게 변했는가?

[누수 가능성]
미래 정보가 들어갈 가능성이 없는가?

[실행 비용]
추론 시간이 얼마나 증가/감소했는가?
```

---

# 35. 절대 원칙

> **성능을 올리기 위해 데이터 누수를 허용하지 않는다.**

> **현재 투구 이전에 알 수 없는 정보는 feature로 사용하지 않는다.**

> **Train에서 작동하는 코드가 아니라 실제 평가 서버에서 작동하는 코드를 최종 목표로 한다.**

> **모델 정확도가 아니라 확률의 품질을 최적화한다.**

> **모든 변경은 Brier Score와 시간 순서 검증을 기준으로 판단한다.**

---

# 36. 근거 없는 추측 금지

에이전트는 **확인한 것과 추측한 것을 반드시 구분해서 말한다.**

## 금지

* 확인하지 않은 원인을 원인으로 단정하는 것
* 코드나 데이터를 읽지 않고 동작을 서술하는 것
* 문자열·파일명·주석만 보고 의미를 확정하는 것
* 한 번의 관측으로 인과를 주장하는 것

## 허용

* **근거 있는 추론** — 무엇을 근거로 무엇을 추론했는지 함께 밝히는 경우
* 가설을 가설이라고 명시하고, 그것을 검증할 방법을 함께 제시하는 것

## 보고 형식

주장할 때는 항상 아래를 분리한다.

```text
확인된 것   : 무엇을, 어떤 명령/파일/수치로 확인했는지
추론한 것   : 어떤 근거에서 무엇을 추론했는지
모르는 것   : 확인하지 못한 채 남은 것
```

## 이 규칙이 생긴 이유 (2026-08-31)

`hierarchical_failure_head` 제출이 공식 1064.689 로 챔피언 1147.224 대비 **-82.5** 를
기록했다. 에이전트는 그 원인을 세 번 단정했고 세 번 다 근거가 무너졌다.

| 주장한 원인 | 무너진 이유 |
|---|---|
| 피처 107개가 학습/서빙에서 불일치하는 버그 | 규칙은 `season < target_season` 으로 폴드·서빙이 동일. 불일치는 의도된 walk-forward 동작이었다 |
| 학습 공간과 서빙 공간의 점수 차 (1503.74 → 1158.85) | 2024 행에 2025용 피처를 붙여 2024 라벨로 채점한 교란된 측정이었다 |
| 서빙 공간 재현이 원리적으로 불가능 | `fit_trackman_context(trackman, mapping, target_season, ...)` 로 2023·2024 컨텍스트를 그대로 생성할 수 있었다 (실측: 프로파일 투수 558 / 606 / 654) |

세 번 모두 **확인 없이 원인을 말한 것**이 문제였다. 원인은 현재도 미규명이다.

> **모르면 모른다고 말한다. 원인 규명은 측정으로만 한다.**
