# 실험 A — Train-set donor 통제 (배경·class 를 통제한 채우기)

- 날짜: 2026-12-07 · 실행: ariel (job 514468 smoke 16장, 514537 본 실행 12개) · 설계(실행 전 고정): [`docs/DONOR_CONTROL_DESIGN.md`](../../docs/DONOR_CONTROL_DESIGN.md)
- 목적: 기존 Train-set baseline(학습 이미지 1장으로 지운 patch 를 채움)에서 순위가 흔들린 이유가 **채운 내용의 배경**인지 확인한다.
  donor 를 test 이미지와 배경 같음/반대 × class 같음/다름으로 골라 채운다.
- **추가 실험이다. 기존 결과·스크립트 기본 동작은 그대로** (기존 1장 donor 를 다시 계산해 기존 trainset MIF AUC 와 12개 run 모두 최대 차 0.0000 으로 재현 확인)
- 코드: `src/donor_control.py`(donor 선택 + forward), `src/donor_analysis.py`(분석), `scripts/ariel/donor_control.sbatch`

## 설정
- 모델 12개: ResNet-18/50 × clean(ρ 0.5) / shortcut(ρ 0.95) × seed 0–2. 평가 이미지 `test_xai800` (4그룹 × 200장)
- 기법: Grad-CAM, IG, RISE, Random (attribution 은 단계 5 결과 재사용). faithfulness 설정은 기존과 동일 (14×14 patch, 4개씩, 50점 곡선, target = 원본 예측 class)
- donor pool: train+val 5,994장. 조건 5개, 이미지당 K = 4장, 점수 = 4장 평균 (donor 의 새도 채우기에 그대로 들어감, 기존 trainset baseline 과 같음)

| 조건 | donor |
|---|---|
| `bg_same-cls_same` | test 이미지와 배경 같음, class 같음 |
| `bg_same-cls_diff` | 배경 같음, class 다름 |
| `bg_opp-cls_same` | 배경 반대, class 같음 |
| `bg_opp-cls_diff` | 배경 반대, class 다름 |
| `random_K4` | pool 전체에서 무작위 4장 (배경·class 통제 없음) |

- 비교 기준: 기존 baseline 4종(black/mean/blur/inpaint)과 기존 1장 trainset
- bootstrap: 그룹별 200장 층화, 2,000회, seed 0 (단계 7–9 와 같음). 구간은 고정된 모델·donor 에 조건부인 평가 이미지 불확실성

## 파일
- `summary.md` — 자동 생성 요약 (사전 판정 포함), `validation_report.md` — 입력 검증 (모두 통과)
- `bg_effect.csv` — run × scope × 기법별 Δ_bg = MIF(같은 배경) − MIF(반대 배경), Δ_cls (같은 배경/반대 배경 각각)
- `bg_paired.csv` — Δ_shortcut − Δ_clean (seed 별 + arch 평균, bootstrap 구간)
- `cond_scores.csv` — run × scope × 기법 × 조건(기존 baseline 포함)별 MIF·LIF·SRG
- `pair_signs.csv`, `reversal_runs.csv` — 기법 쌍 차이 구간·부호, run 별 확정 역전·변별력
- `noise_k4.csv` — random_K4 vs 기존 1장 순위 비교
- `posthoc_existing1.csv` — 보조: 기존 1장 donor 를 사후에 4조건으로 나눈 Δ_bg
- `donors_report.csv`, `donor_train_overlap.csv` — 조건별 pool 크기·재사용, donor 중 학습 split 비율
- `figs/fig_srg_by_donor.png` — 조건별 SRG, `figs/fig_bg_delta.png` — Δ_shortcut − Δ_clean
- 원본(`auc.csv` 64,000행/run, `curves.npz`)은 ariel `outputs/donor_control/` 에만

## 결과

### (2) 배경 효과 — 주 판정: **지지**
Random 순서 MIF 의 Δ_bg (같은 배경 − 반대 배경, class 조건 동일 가중 평균), 800장 전체

| | clean Δ_bg (seed 평균) | shortcut Δ_bg | Δ_shortcut − Δ_clean (seed 0/1/2) | arch 평균 [95%] |
|---|---|---|---|---|
| ResNet-18 | +0.001 | +0.112 | +0.105 / +0.102 / +0.124 | **+0.110 [+0.096, +0.125]** |
| ResNet-50 | +0.002 | +0.070 | +0.067 / +0.068 / +0.068 | **+0.068 [+0.055, +0.082]** |

- 두 arch 모두 seed 3/3 양수, 구간 0 제외 → 사전 기준 **지지**
- clean 모델은 배경이 같은 donor 와 반대인 donor 로 채워도 Random 곡선이 거의 같다 (Δ ≈ 0). shortcut 모델은 같은 배경 donor 로 채우면 확률이 더 유지된다
- Grad-CAM·IG·RISE 순서로 봐도 같은 방향 (Δ_shortcut − Δ_clean: R18 +0.12 / +0.12 / +0.14, R50 +0.09 / +0.08 / +0.11, 모두 3/3 양수·구간 0 제외)
- **그룹에 따라 방향이 다르다** (Random MIF, arch 평균 diff): aligned R18 +0.247 [0.234, 0.259], R50 +0.233 [0.220, 0.244] /
  conflicting R18 −0.026 [−0.052, −0.000], R50 −0.097 [−0.120, −0.073]. 전체의 양수는 aligned 가 만든다.
  conflicting 에서는 shortcut 모델이 오히려 반대 배경 donor 에서 확률을 더 유지한다 (shortcut 모델의 conflicting 예측은 배경 쪽 class 를 따르는 경우가 많아서일 수 있음 — 확인 안 함)

### 보조 — class 효과 Δ_cls (판정에 안 씀)
Random MIF, Δ_cls = MIF(class 같음) − MIF(class 다름), seed 평균, 전체

| | 같은 배경에서 | 반대 배경에서 |
|---|---|---|
| R18 clean / shortcut | +0.231 / +0.070 | +0.226 / +0.095 |
| R50 clean / shortcut | +0.233 / +0.100 | +0.225 / +0.114 |

- **donor 의 class(= donor 의 새)가 배경보다 효과가 크다.** clean 모델에서는 Δ_cls ≈ 0.23 인데 Δ_bg ≈ 0, shortcut 모델에서도 Δ_cls(0.07–0.11)가 Δ_bg(0.07–0.11)와 비슷하다
- 즉 Train-set 채우기에서 점수를 움직이는 것은 배경만이 아니고 donor 의 새가 더 크다. shortcut 모델은 새에 덜, 배경에 더 반응한다

### (3) 순위 역전 — 주 판정(SRG): **판정 불가**
- 12개 run 모두 `bg_same-cls_same` 이 변별력 부족 (기법 간 SRG 차이 평균 0.13, 기준 baseline 4종 평균 0.28–0.33 의 절반 미만) → 판정 가능 run 0/12 → 사전 규칙대로 **"판정 불가"**. MIF(보조)도 같은 이유로 판정 불가
- 원인: class 같은 donor 는 같은 class 의 새를 채워 넣어, 어느 기법으로 지워도 확률이 남는다 (`bg_same-cls_same` Random MIF 0.74–0.79, 기준 baseline 0.64–0.74). 곡선이 기법과 상관없이 높아져 기법 간 차이가 줄어든다. `bg_opp-cls_same` 도 9/12 run 변별력 부족
- **기술 통계 (사전 판정 아님):** 변별력 충분한 조건의 SRG 확정 역전 run 수 — `bg_same-cls_diff` 8/12, `bg_opp-cls_diff` 8/12, `random_K4` 7/12, 기존 1장 6/12.
  역전은 모두 Grad-CAM–RISE 쌍 (기준 baseline 에서는 RISE 가 Grad-CAM 과 같거나 높고, class 다른 donor 에서는 Grad-CAM SRG 가 크게 오름: R18 clean 0.55 vs 0.37).
  class 다른 두 조건 사이에 배경에 따른 역전 수 차이는 보이지 않는다
- 참고: 기존 1장 trainset 의 SRG 역전은 점 추정 부호로는 12/12 run 이었으나, 구간 0 포함을 동점으로 처리하면 6/12 (MIF 3/12)

### (4) donor 1장 잡음: **1장 결과의 순위는 K = 4 평균과 일치**
- random_K4 vs 기존 1장: 두 쪽 모두 구간 0 을 제외하며 부호가 반대인 쌍이 있는 run — SRG 0/12, MIF 0/12 (기준 3/12 이상)
- 차이는 한쪽만 동점인 경우뿐 (예: Grad-CAM–RISE 가 1장에서는 동점, K = 4 에서는 확정)

### 보조 (탐색) — 기존 1장 donor 사후 4조건 분해
Random MIF Δ_bg (seed 평균, 전체): R18 clean +0.027 / shortcut +0.166, R50 clean +0.018 / shortcut +0.142.
aligned 에서 shortcut +0.24 / +0.21, conflicting 에서 −0.02 / −0.07 로, 통제 실험과 같은 모양. 1장·조건별 이미지 수가 달라 판정에 쓰지 않음

## 판정 요약 (사전 기준)
| 항목 | 판정 |
|---|---|
| (2) 배경 효과 (Random MIF Δ_shortcut − Δ_clean) | **지지** (두 arch 3/3, 구간 0 제외) |
| (3) 같은 배경·같은 class donor 에서 역전 감소 | **판정 불가** (같은 class donor 가 기법 간 차이를 없앰, 판정 가능 run 0/12) |
| (4) donor 1장 잡음 | **순위를 바꿀 만큼 크지 않음** (0/12) |

한 줄: **shortcut 모델은 Train-set 채우기의 배경에 반응한다 (clean 모델은 반응하지 않음). 다만 채운 이미지의 새(class)가 배경보다 큰 효과를 내고, 이 설계로는 배경을 맞추면 순위 역전이 줄어드는지 판정할 수 없었다.**

## 한계
- **donor 중 학습 split 비율이 clean ≈ 0.58, shortcut ≈ 0.20 으로 다르다** (통제 조건 4개, random_K4·기존 1장은 ≈ 0.28).
  clean(ρ 0.5) split 이 소수 조합(waterbird·land 189장, landbird·water 650장)을 대부분 포함하기 때문. clean–shortcut 비교에 이 차이가 섞여 있다.
  clean 모델의 Δ_bg 가 ≈ 0 이라 이것이 배경 효과를 만들었을 가능성은 낮아 보이지만 분리하지 않았다 ("학습 split 에 없는 donor 만" 분석은 결과 전 사전 등록하지 않아 하지 않음)
- 소수 pool 은 donor 재사용이 많다 (189장 pool: 이미지당 최대 10–13회, 평균 4.3회)
- donor 의 새가 채우기에 들어가므로 "배경" 조건이 배경만 바꾸는 것이 아니다. class 효과가 커서 (3) 이 판정 불가가 됨 — 새를 지운 donor(예: inpaint 된 배경만)로 다시 하면 배경만 분리할 수 있음 (하지 않음)
- 순위 대상이 기법 3개(쌍 3개)라 역전 수가 거칠다. bootstrap 구간은 학습 seed 수준의 유의성이 아님
- 분석 코드 수정 1건: 본 실행 결과로 처음 돈 clean–shortcut 짝 계산에서 pandas `query` 의 변수 참조 오류 → 같은 조건의 불리언 인덱싱으로 바꿈 (계산 내용 변화 없음)
