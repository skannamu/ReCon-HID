# D1 A_conf 설계(초안, 2026-11-30; D0 동결 때 protocol에 포함)

원칙
- A_conf는 **D0 동결 뒤에** 확증용 seed로 한 번 생성함. 동결 전에는 생성 코드를 만들고 **dev seed**(확증 seed와 겹치지 않는 대역)로 형식·유효성만 확인하며, 어떤 탐지기로도 채점하지 않음.
- 모든 세트는 기존 N10 파이프라인 함수(`FeatureExtractorV2.extract_states` → `WindowBuilder.build` → `validate_raw_events/states/windows` → 파일 기록)를 그대로 써서 schema v2 window를 만듦. label = `attack`, input_source는 세트별로 구분.
- A_conf는 split과 무관한 하나의 고정 세트이고, 90개 split의 모든 모델이 같은 세트를 채점함(split 간 짝짓기).
- seed: 확증용은 ≥ 3,000,000,000 대역의 master seed 하나에서 파생. D0에는 master seed의 sha256만 적고(commitment), 생성 후 seed를 공개함. dev seed는 2,500,000,000–2,599,999,999 대역.
- 세션 길이: A_final과 같게 84 keystroke(세션당 window 약 35개).

## X1 — González 3자 합성기(외부, CC BY-NC 3.0)
- 원천: `gonzalez/DATASET.zip`. 묶음 {GAY, GUN, REVIEW(PROSODY=SBU 파생), LSIA, KM}.
- 합성기 5종(Average, Gaussian, Histogram, NonStationaryHistogram, Uniform) × 변형 3종(BetweenSubject, WithinSubject1, WithinSubjectAll) = 15 조합.
- 조합마다 10세션(묶음마다 2세션), 사용자 파일은 묶음 안에서 이름순 정렬 후 seed로 무작위 선택. 84행 미만 파일은 제외. 앞에서부터 84행 사용.
- 변환 규칙(가정): 행 i = 키 VK_i, hold HT_i(ms), flight FT_i(ms) = 키 i를 뗀 시점부터 키 i+1을 누르기까지. p_0 = 1 s, r_i = p_i + HT_i, p_{i+1} = r_i + FT_i. 마지막 행의 FT는 쓰지 않음.
  - 최소 보정(횟수 기록): p_{i+1} ≤ p_i이면 p_{i+1} = p_i + 1 ms(누름 순서 유지). 같은 키가 떼기 전에 다시 눌리면 r_i = p_{i+1} − 1 ms. HT ≤ 0이면 1 ms.
  - 반대 해석(FT_i = 이전 키 뗌 → 키 i 누름) 결과는 민감도 분석으로만 보고.
- scenario 이름: `x1_<synth>_<variant>`(예: `x1_histogram_between`).
- 주의: PROSODY 파생 사용자는 D2 외부 정상 사용자(SBU)와 같은 모집단임. 타이핑 내용(VK 순서)은 원 사용자의 실제 텍스트이므로 raw 파일을 배포하지 않음.

## X2 — QUACK식 생성기를 SBU에 적합(외부 사람 데이터, N10 미사용)
- 적합 데이터: `prosody_feature_v2` SBU raw event에서 얻은 HT·FT(사용자 전체 pooled). 적합용 사용자와 키 순서 원천 사용자를 seed로 나눔(절반씩).
- 생성기 4종: Uniform(pooled 범위), Gaussian(평균·SD, 0 이하 절단), Histogram(경험분포 표본), NS-Hist(세션 위치 4구간별 경험분포).
- 키 순서: 원천 사용자의 실제 세션에서 연속 84키 구간을 seed로 선택하고, 타이밍만 생성기로 바꿈.
- 생성기마다 30세션(총 120). scenario `x2_<gen>`.

## N — 사전 선언 새 family 2개(N10 생성기 `raw_attack_generator`의 정책 공간)
- 조건: modifier 확률 0(Ctrl chord 문제 회피), 기존 9개 base(학습 6, held-out 3)와의 표준화 거리(각 파라미터를 clamp 범위로 나눈 유클리드 거리)가 기존 base끼리의 최근접 거리 중앙값 이상.
- 후보(동결 전 거리 확인 후 확정):
  - N1 `metronome_slow`: IKI 260±6 ms, hold 95±5, pause .01/600, corr .01, mod 0, rep 0, ovl .02.
  - N2 `rollover_fast`: IKI 85±22, hold 140±35, pause .03/700, corr .05, mod 0, rep .01, ovl .45.
- family마다 12세션, mutation 강도 0.10 한 번(A_final과 같음). scenario = family 이름.

## R — 기존 held-out family 새 seed(보조, 근접성 편향 때문에 secondary)
- high_variance_mimic, long_hold_mimic, sparse_shortcut_pause × 8세션, A_final 생성 경로 그대로, seed만 새 대역.

## floor — Test 참가자 본인 타이밍 replay(바닥값만 보고, 가설 아님)

## primary 지표 계산 시 가중(동결 때 확정할 제안)
- primary 평가 세트 = N ∪ X1 ∪ X2. 세트 크기가 달라(세션 24 / 150 / 120) X1·X2가 결과를 지배하지 않도록, pAUC 계산에서 공격 window에 **세트별 총 가중치가 같도록** sample weight를 줌(정상 window 가중치 1).
