# experiments — 핵심 실험 스크립트

원래 작업 폴더에는 일회성 실험 스크립트가 600개 넘게 있었습니다. 그중 **연구 흐름에서 결정적이었던 것만** 골랐습니다.

> ⚠️ 참고용입니다. 원래 폴더의 데이터·캐시 경로(`.work/`, `.final/`, `oof20xx/` 등)와 다른 스크립트에 의존하므로 이 저장소만으로는 실행되지 않습니다.

| 스크립트 | 무엇을 검증했나 | 관련 문서 |
|---|---|---|
| `recombine_blend.py` | 프로덕션과 동일한 블렌드 재조합 로직. 거의 모든 실험의 공용 유틸 | 02 - 5단계 |
| `hpo_mfast_r_v33_walkforward.py` | R 전용 mfast 멤버의 walk-forward HPO (잔차 LUT가 import) | 02 - 5단계 |
| `eval_r_only_platt_candidate.py` | R 전용 Platt 보정 후보 도출 | 02 - 3단계 |
| `eval_platt_generalize_2023.py` | 2024 피팅 → 2023 재피팅 없이 적용 | 02 - 3단계 |
| `eval_platt_reliability.py` | 시드 반복, 5-fold, 부트스트랩 신뢰도 | 02 - 3단계 |
| `eval_r_platt_final_scorecard.py` | 3개 연도 최종 스코어카드 | 02 - 3단계 |
| `eval_v31_fold2022_independent.py` | v31 실패를 탐색에 쓰지 않은 2022 폴드로 역추적 | 02 - 4단계, 04 - 4번 |
| `eval_hgb_only_r_fold2022.py` | hgb 재조정만 분리해서 2022 검증 | 02 - 4단계 |
| `refix_v32_pickle_numpy126.py` | 서버 numpy 1.26 버전으로 재피클링 | 04 - 14번 |
| `eval_v40_lut_strict_2023.py`, `eval_v40_lut_strict_2024.py` | v40 잔차 LUT의 엄격한 연도별 검증 | 02 - 5단계 |
| `eval_v40_platt_lut_fm_sweep.py` | Platt × LUT × FM 조합 스윕 | 02 - 5단계 |
