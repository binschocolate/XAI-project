# 분석 B — 기존 결과 재계산 (SD 분해 · 동점 처리 역전 · 새 영역 비율)

- 날짜: 2026-12-07 · CPU, 새 forward 없음 · 설계(실행 전 고정): [`docs/DONOR_CONTROL_DESIGN.md`](../../docs/DONOR_CONTROL_DESIGN.md) 분석 B
- 대상: 모델 24개 (R18·R50 × ρ 0.5/0.75/0.95/0.99 × seed 0–2), `outputs/faithfulness_m6` (기법 6종 × baseline 5종), attribution 은 단계 5 결과
- 코드: `src/reanalysis.py`. **기존 결과 파일은 바꾸지 않음.** 기존 CSV 와 같은 값을 다시 계산해 대조 (`validation_report.md`, 모두 통과)

## 파일
- `b1_sd.csv`, `b1_ratio.csv` — baseline 5종에 대한 점수 SD (MIF, MRG = Random MIF − 기법 MIF, Random MIF), ρ / ρ 0.5 배율
- `b2_pair_ci.csv` — 기법 쌍 × 지표 × scope × baseline 의 차이·bootstrap 구간, `b2_reversals.csv` — 점 추정 역전 vs 확정 역전,
  `b2_sensitivity.csv` — S (점 추정 / 동점 처리), `b2_D.csv` — D = S_ρ − S_0.5
- `b3_lift.csv` — 상위 20% patch(39칸)의 새 픽셀 비율 / 이미지 전체 새 비율 (lift, 차이), `b3_trend.csv` — ρ 에 따른 경향
- `figs/fig_b1_sd_ratio.png`, `figs/fig_b3_lift.png`. 이미지별 B3 값은 ariel `outputs/reanalysis/b3_per_image.csv.gz`

## 결과 (scope = all, seed 평균 / seed 값은 `summary.md`)

### B1. 점수 SD — MIF 의 증가는 Random 을 뺀 MRG 에서는 대부분 사라진다
| MIF SD 배율 (ρ / ρ 0.5) | R18 0.75 / 0.95 / 0.99 | R50 0.75 / 0.95 / 0.99 |
|---|---|---|
| Grad-CAM | 0.84 / 1.82 / 2.32 | 1.23 / 2.75 / 5.72 |
| RISE | 0.88 / 1.40 / 1.63 | 0.95 / 1.41 / 2.13 |
| LIME | 1.08 / 1.67 / 1.90 | 1.11 / 1.96 / 3.33 |
| SmoothGrad | 0.97 / 1.73 / 2.67 | 1.00 / 2.23 / 4.32 |
| IG | 0.50 / 1.19 / 1.42 | 0.89 / 0.84 / 1.78 |
| (Random MIF) | 0.64 / 0.66 / 0.81 | 0.98 / 1.00 / 1.72 |

- MRG(같은 baseline 의 Random MIF 를 뺀 값)의 SD 배율은 Grad-CAM 0.6–1.2, RISE 0.9–1.1, LIME 0.6–1.0, SmoothGrad 0.7–1.5, IG 1.3–1.7
- 즉 shortcut 모델에서 기법 점수가 baseline 에 따라 더 흔들리는 것 중 상당 부분은 **Random 순서로 지워도 같이 생기는 baseline 수준의 변화**이고,
  Random 대비 상대값(MRG)으로는 일관된 증가가 없다 (IG 만 예외로 증가)

### B2. 동점 처리 — 확정 역전은 aligned MIF 에서만 ρ 와 함께 늘어난다
확정 역전 run 수 (기법 3개 쌍 3개 × seed 3 = 최대 9, R18 / R50)

| | ρ 0.5 | 0.75 | 0.95 | 0.99 |
|---|---|---|---|---|
| MIF aligned | 2 / 0 | 3 / 2 | 7 / 8 | 7 / 8 |
| MIF all | 1 / 1 | 1 / 0 | 0 / 1 | 3 / 0 |
| SRG all | 2 / 1 | 3 / 3 | 3 / 2 | 2 / 1 |
| SRG conflicting | 2 / 2 | 0 / 2 | 0 / 0 | 0 / 0 |

- 점 추정 부호로 센 기존 방식보다 동점 처리 후 수가 줄어든다 (예: SRG all ρ 0.5 R50 3 → 1)
- 동점 처리 S (seed 평균): MIF aligned R18 0.28 → 0.48 → 0.85 → 0.84, R50 0.13 → 0.37 → 0.94 → 1.05. MIF all·SRG 는 ρ 와 함께 늘지 않음
- **기존 ρ 수준 결론과 같다**: 순위 민감도 증가는 aligned MIF 라는 특정 조건에서만 보인다

### B3. 새 영역 attribution 비율 — ρ 가 높을수록 모든 기법에서 새 비율이 줄어든다
상위 20% patch 의 새 픽셀 비율 lift (1 = 우연 수준)

| | R18 ρ 0.5 → 0.75 → 0.95 → 0.99 | R50 |
|---|---|---|
| Grad-CAM | 2.97 → 2.89 → 2.47 → 2.10 | 2.96 → 2.89 → 2.34 → 1.83 |
| RISE | 2.03 → 1.75 → 1.36 → **1.03** | 2.07 → 1.95 → 1.52 → 1.14 |
| LIME | 2.42 → 2.37 → 1.92 → 1.53 | 2.38 → 2.34 → 1.99 → 1.57 |
| IG | 1.74 → 1.72 → 1.58 → 1.47 | 1.74 → 1.72 → 1.59 → 1.44 |
| SmoothGrad | 3.19 → 3.15 → 3.01 → 2.94 | 3.09 → 3.08 → 2.96 → 2.88 |
| Random | 0.99 (전부) | 0.99 |

- shortcut(ρ 0.95) < clean: Random 을 뺀 5기법 × 2 arch 모두 seed 3/3. Spearman(ρ, lift) 은 모든 seed 음수 (평균 −0.93 ~ −1.00)
- RISE 가 가장 크게 줄어 ρ 0.99 R18 에서 우연 수준. landbird·land 그룹에서는 ρ 0.95 이상에서 1 미만 (R18 0.77 / 0.67, R50 0.73 / 0.56) → 새보다 배경을 고른다
- SmoothGrad 가 가장 적게 줄어든다 (gradient 계열은 새 경계 같은 국소 신호를 계속 잡는 것으로 보임 — 확인 안 함)
- Grad-CAM 은 conflicting·waterbird·land 에서 크게 줄어든다 (R18 ρ 0.99 waterbird·land 1.41)

## 한계
- B3 는 attribution 이 새를 가리키는 정도이지 모델이 실제로 새를 쓰는지(faithfulness)가 아니다. 새 mask 는 CUB segmentation 을 224 로 줄인 것
- B1 배율은 ρ 0.5 의 SD 가 작을 때 커지기 쉽다 (R50 Grad-CAM 5.72 등). seed 간 차이가 크다 (`summary.md`)
- B2 는 기법 3개(쌍 3개)라 역전 수가 거칠다. bootstrap 구간은 평가 이미지 불확실성이며 학습 seed 수준이 아니다
