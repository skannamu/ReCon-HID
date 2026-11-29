# D1 A_conf 설계(초안, 2026-11-30; D0 동결 때 protocol에 포함)

원칙
- A_conf는 **D0 동결 뒤에** 확증용 seed로 한 번 생성함. 동결 전에는 생성 코드를 만들고 **dev seed**(확증 seed와 겹치지 않는 대역)로 형식·유효성만 확인하며, 어떤 탐지기로도 채점하지 않음.
- 모든 세트는 기존 N10 파이프라인 함수(`FeatureExtractorV2.extract_states` → `WindowBuilder.build` → `validate_raw_events/states/windows` → 파일 기록)를 그대로 써서 schema v2 window를 만듦. label = `attack`, input_source는 세트별로 구분.
- A_conf는 split과 무관한 하나의 고정 세트이고, 90개 split의 모든 모델이 같은 세트를 채점함(split 간 짝짓기).
- seed: 확증용은 ≥ 3,000,000,000 대역의 master seed 하나에서 파생. D0에는 master seed의 sha256만 적고(commitment), 생성 후 seed를 공개함. dev seed는 2,500,000,000–2,599,999,999 대역.
- 세션 길이: A_final과 같게 84 keystroke(세션당 window 약 35개).

## X1 — González 3자 합성기(외부, CC BY-NC 3.0)
- 원천: `gonzalez/DATASET.zip`. 묶음 {GAY, GUN, REVIEW(이 셋은 SBU prosody 파생), LSIA, KM}.
- 합성기 5종(Average, Gaussian, Histogram, NonStationaryHistogram, Uniform) × **변형 5종 전부**(BetweenSubject, WithinSubject100, WithinSubject500, WithinSubject2500, WithinSubjectAll) = 25 조합. (세션 3 정정: 초안의 "WithinSubject1"은 존재하지 않는 이름. 선택 편향을 없애려고 5종 모두 사용.)
- 조합마다 묶음당 2세션(조합당 10, 총 250세션). 사용자 파일은 묶음 안에서 이름순 정렬 후 seed로 무작위 선택. 84행 미만 파일은 제외. 앞에서부터 84행 사용.
- **변환 규칙(세션 3 확정): FT_i = 키 i 누름 → 키 i+1 누름(press→press, DD).** p_0 = 1 s, p_{i+1} = p_i + FT_i, r_i = p_i + HT_i.
  - 근거(원 논문 페이지는 403으로 접근 불가, 데이터로 판별, 집계값만 사용): SBU 파생 HUMAN 파일의 FT(중앙값 136–144 ms, p10 64–69, p90 352–361, 음수 1.9–2.1%)가 같은 SBU 원자료의 press→press(중앙값 136–146, 음수 0%)와 일치하고 release→press(중앙값 36–47, 음수 27–30%)와 불일치. 이웃 hold와의 Spearman 지문(FT_i–HT_i, HT_{i+1}, HT_{i−1})도 González −0.013/+0.015/+0.067, SBU DD 정방향 −0.050/−0.063/+0.067, UU 정방향 −0.348/+0.187/+0.045, UD −0.391/−0.099/+0.031 → DD 정방향.
  - 변환 결과 확인(dev seed): 뗌→누름 음수 28%, 누름 시 겹침 33%(사람 SBU 27–30%). 반대 해석(UD)은 겹침 1%로 비현실적.
  - 최소 보정(횟수 기록): p_{i+1} ≤ p_i이면 p_{i+1} = p_i + 1 ms(누름 순서 유지, dev에서 3.2% = 원자료 음수 FT 비율). 같은 키가 떼기 전에 다시 눌리면 r_i = p_{i+1} − 1 ms. HT ≤ 0이면 1 ms.
  - 반대 해석(`--ft-convention ud`) 결과는 민감도 분석으로만 보고.
- 데이터 특성(공개): González HUMAN·합성 세션에는 연속 동일 키가 0%(SBU 원자료 5%) → corpus 전처리에서 제거된 것으로 보임. 근접성·한계에 기록.
- scenario 이름: `x1_<synth>_<variant>`.
- 주의: SBU 파생 묶음(GAY·GUN·REVIEW)은 D2 외부 정상 사용자(SBU)와 같은 모집단임. 타이핑 내용(VK 순서)은 원 사용자의 실제 텍스트이므로 raw 파일을 배포하지 않음.

## X2 — QUACK식 생성기를 SBU에 적합(외부 사람 데이터, N10 미사용)
- 적합 데이터: `prosody_feature_v2` SBU state의 hold(HT)와 **press→press 간격(DD, X1·González·QUACK!과 같은 규약)**. 적합용(FIT) 사용자와 키 순서 원천(SOURCE) 사용자를 seed로 반분(529/529). FIT 세션 전체 사용.
- **절단(세션 3 수정):** HT·DD 각각 pooled FIT 값의 [p1, p99]만 사용(멈춤은 p99까지 포함, 더 긴 휴식은 제외). dev 적합: HT p1–p99 9–280 ms(절단 후 105.6±37.0), DD 29–2,234 ms(201±214, 중앙값 144). 절단 전 SD는 HT 551, DD 2,872 ms(이상값).
- 생성기 4종: Uniform(U[p1, p99]), Gaussian(절단 자료의 평균·SD, [p1, p99]로 rejection 절단), Histogram(절단 자료 bootstrap), NS-Hist(세션 위치 4구간별 절단 자료 bootstrap). HT와 DD는 독립.
- 키 순서: SOURCE 사용자의 실제 세션에서 연속 84키 구간을 seed로 선택하고 타이밍만 생성기로 바꿈. p_{i+1} = p_i + DD_{i+1}, r_i = p_i + HT_i.
- 생성기마다 30세션(총 120). scenario `x2_<gen>`.

## N — 사전 선언 새 family 2개(N10 생성기 `raw_attack_generator`의 정책 공간)
- 조건: modifier 확률 0(Ctrl chord 문제 회피), 기존 9개 base(학습 6, held-out 3)와의 표준화 거리(각 파라미터를 clamp 범위로 나눈 유클리드 거리)가 기존 base끼리의 최근접 거리 중앙값 이상.
- 확정(세션 2, 거리 규칙 적용; 기준 = 기존 base 최근접 거리 중앙값 0.370):
  - N1 `metronome_slow`: IKI 260±6 ms, hold 95±5, pause .01/600, corr .01, mod 0, rep 0, ovl .02(최근접 0.547).
  - N2 `staccato_burst`: IKI 55±40, hold 22±8, pause .22/320, corr .12, mod 0, rep .06, ovl 0(최근접 burst_pause 0.638).
  - 탈락: `rollover_fast`(long_hold_mimic과 0.239 < 0.370), `hesitant_repeat`(1.161, 지나치게 극단적이라 제외).
  - 생성기가 policy.family를 읽지 않으므로 placeholder 'jittered_mimic'으로 생성하고 scenario에 새 이름을 기록.
- family마다 12세션, mutation 강도 0.10 한 번(A_final과 같음). scenario = family 이름.

## R — 기존 held-out family 새 seed(보조, 근접성 편향 때문에 secondary)
- high_variance_mimic, long_hold_mimic, sparse_shortcut_pause × 8세션, A_final 생성 경로 그대로, seed만 새 대역.

## floor — Test 참가자 본인 타이밍 replay(바닥값만 보고, 가설 아님; 세션 3 확정)
- 본인 타이밍을 그대로 재생한 window는 정상 window와 구별할 수 없으므로 floor는 해석적으로 TPR = Test FPR, 표준화 pAUC = 0.5(McClish 기준 무작위)임. 따로 생성하지 않고 D3 표에 기준선으로 표기.
- 경험적 대응물은 Phase F의 물리 replay(donor가 Test인 split)로 보고.

## primary 지표 계산 시 가중(동결 때 확정할 제안)
- primary 평가 세트 = N ∪ X1 ∪ X2. 세트 크기가 달라(세션 24 / 250 / 120) X1·X2가 결과를 지배하지 않도록, pAUC 계산에서 공격 window에 **세트별 총 가중치가 같도록** sample weight를 줌(정상 window 가중치 1).
