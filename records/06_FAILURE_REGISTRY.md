# Failure Registry

## A. Static pitcher information — repeated failure
투수의 물리 능력치 평균/상위 지표, 구종별 제구율, 변동성, 스타일 PCA/군집, 임베딩 등은 반복적으로 실패했다.

대표 결과:
- TrackMan 평균 물리 지표 19개: -12점
- 상위 6개: -4.2점
- 구종별 투수 제구율: -15.7 / -5.3
- 스타일 PCA+군집: -21.2점
- 임베딩: -14.1점

해석:
`pitcher_id`의 CatBoost 순서형 target statistics가 투수 정체성/정적 실력을 이미 많이 흡수한다.

결론:
새로운 정보원이 없는데 AutoEncoder/Contrastive/Node2Vec 등 표현만 바꾸는 것은 우선순위가 낮다.

## B. Existing-information recombination
기존 피쳐가 이미 같은 정보를 담고 있는 실험:
- prev1/3/5 차분
- z-score/표준오차
- 중심화 상호작용
- command_index
- 투수별 구종 선택

특히 투수별 구종 선택은 `exp_ctrl_gap`과 상관 0.988.

## C. Train/serve asymmetry
TrackMan은 학습 데이터에 일부 연결 가능하지만 2025 test에는 없다.

따라서 현재 구종/현재 물리값/직전 공 같은 정보는 직접 serving feature가 될 수 없다.

## D. Rule violation
금지되는 방식:
- test 내부 rolling
- 직전 test 행의 성공 여부 사용
- test 내 누적 leverage
- 2025 동료들의 진행 성적 기반 순위

## E. Weak signal / noise
- 상황 난이도: 선형 상관 -0.0149, 직접 학습 -18.5
- 투수×타자: 관문 -10.1
- 투수×상대팀: 일부 깊어졌지만 기각
- 조건부 상황 성적: 불안정
- 명시적 수치 상호작용 7개: 난수 대조군과 구분 불가

## F. Implementation / methodology accidents
- 30구 미만 결측 처리: -10.6. 진단은 맞지만 4.3%를 자른 것이 과함.
- `game_type` 제거: -42.2, F에서는 -148.6. 단순 레벨 보정 변수가 아니라 다른 피쳐의 해석을 바꾸는 상호작용 축.
- 1군/2군 분리 학습: -170. R 전용 모델이 크게 하락. pitcher target statistics가 리그를 합쳐 계산되기 때문.
- Platt 보정: 기울기 전이 실패.

## G. Critical failure: season × game_type
`cx_season_gt` 하나가 포함된 상호작용 블록:
- 2021: -422.3
- 2024: -93.1

원인:
평가 시즌의 `season|game_type` 수준이 학습에서 미관측 수준이 된다.

규칙:
**시계열 분할에서는 `season`을 결합 범주형으로 사용하지 않는다.**
연속형 `season` 사용은 현재 총정리에서 외삽으로 허용된 것으로 기록되어 있다.
