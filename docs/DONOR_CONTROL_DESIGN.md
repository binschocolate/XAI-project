# Train-set donor 통제 실험 (A) + 기존 결과 재분석 (B) (2026-12-07, 실행 전에 고정)

> 2026-12-07 보완 (실행 전, 결과 보기 전): (3) 주 판정 지표를 SRG 로, MIF 는 보조. 판정 불가 규칙 추가. 보조 지표 Δ_cls 추가

## 왜 하나
기존 분석에서 순위 역전과 SRG 불안정은 거의 모두 **Train-set baseline** 에서 나왔다 (단계 7–9, H3-1 실험 A).
Train-set baseline 은 지운 자리를 이미지마다 무작위 다른 이미지 1장(donor)의 같은 위치 픽셀로 채운다.
**실험 A** 는 donor 의 내용(배경 장소·새 class)을 통제해서, 이 불안정이 "채운 내용" 때문인지 확인한다.
**분석 B** 는 새 forward 없이 기존 결과를 다시 계산해서 점수 변동의 출처(B1), 동점을 고려한 순위 역전(B2), 새 영역 attribution(B3)을 본다.
기존 결과(`results/`, `outputs/`)와 기존 스크립트의 기본 동작은 바꾸지 않는다. 이 실험은 **추가 분석**으로 보고한다.

## 실제 설정 확인 (2026-12-07, 코드·파일 기준)
- 기존 Train-set baseline (`src/faithfulness.py` `load_trainset_fills`): train+val pool(`metadata.csv` split 0·1, **5,994장**)에서
  `default_rng(0).choice(5994, 800, replace=False)` 로 test 이미지마다 1장. donor 의 **새까지 포함한** 같은 위치 픽셀을 넣는다
  → 이 문서의 "class 같음/다름"은 지운 자리에 들어가는 donor 새의 종류를 뜻한다
- pool 은 팀 학습 split(1,678장)이 아니라 Waterbirds train+val 전체 → donor 가 그 모델의 학습 이미지일 수 있다 (기존 결과도 같음)
- pool 의 (y, place) 크기: landbird·land 3,965 / landbird·water 650 / waterbird·land **189** / waterbird·water 1,190
- 곡선: 14×14 patch, 4 patch 마다 1점 = 50점, target = 원본 예측 class (단계 5 `meta.csv`), fp16 autocast
- 기존 1장 donor 의 (배경, class) 조건은 사후로 보면 거의 균등: 같은 배경 201(class 다름)/204(같음), 반대 배경 190/205
- `outputs/faithfulness_m6/` (24개 run, 기법 6개) 의 기존 12개 run 은 `outputs/faithfulness/` (기법 4개) 와 gradcam·ig·rise·random 값이 완전히 같음 (확인함)
- segmentation mask: `outputs/h3/prep/test_masks.npz` 의 `bird` (800,224,224), 모델 입력과 같은 Resize256→CenterCrop224, 파일명 순서 = `splits/test_xai800.csv` (확인함). 이미지별 새 면적 비율 최소 0.027, 평균 0.175
- H3 의 donor(`outputs/h3/prep/donors.npz`)는 **새를 지운 자연 배경 128장 bank** 에서 장소만 통제했고 측정은 Δp 였다.
  실험 A 는 새가 포함된 원래 Train-set 방식 그대로, 배경과 class 를 함께 통제하고 faithfulness 곡선을 잰다

---

## 실험 A — Train-set donor 통제 (GPU, 기존 12개 모델)

### 대상
- 모델 12개: resnet18/50 × rho050/095 × seed 0–2. test_xai800 800장, 기존 attribution map 재사용 (`outputs/attributions/<run>/`)
- 기법: gradcam, ig, rise, random. baseline 은 Train-set 변형만 (black/mean/blur/inpaint 는 기존 결과 `outputs/faithfulness/` 사용)

### donor 조건 (test 이미지 (y, p) 기준, 이미지당 K = 4장)
| 조건 | donor 의 (y, place) |
|---|---|
| `bg_same-cls_same` | (y, p) |
| `bg_same-cls_diff` | (1−y, p) |
| `bg_opp-cls_same` | (y, 1−p) |
| `bg_opp-cls_diff` | (1−y, 1−p) |
| `random_K4` | pool 전체 (기존 방식, 장 수만 4장) |

- donor 는 pool(5,994장)에서 뽑는다. seed 0 고정, test 이미지 순서(attr_idx)대로. **한 이미지 안에서는 중복 없이**, 이미지 간에는 독립 추출(재사용 허용).
  조건 하나에서 test 그룹 하나(200장 × 4 = 800번)가 pool 하나를 쓰므로 650·189장 pool 은 재사용이 필수다.
  조건별 pool 크기, donor 고유 개수, 최대 재사용 횟수를 보고한다
- donor 목록은 한 번 만들어 `outputs/donor_control/donors.csv` 에 저장하고 12개 모델이 같이 쓴다
- **학습 split 겹침:** donor 중 해당 run 의 학습 split(`splits/train_rho{050,095}_seed{s}.csv`)에 속한 비율을 run × 조건별로 보고하고 README 한계에 적는다
- 모든 donor 별 MIF·LIF AUC 를 저장한다 (`auc.csv`: 이미지 × 기법 × 조건 × donor). 이미지 점수 = donor 4장 평균

### 분석 (scope: all / aligned / conflicting, seed 3개 값 모두 표기)
bootstrap 은 기존 단계 7–9 와 같다: 4그룹 각 200장 복원추출, 2,000회, seed 0, 같은 추출을 모든 run·조건에 적용.
donor 는 고정이므로 **구간에 donor 추출 불확실성은 들어가지 않는다** → donor 4장 사이 SD 를 따로 보고한다.

1. 조건별 Random 순서 MIF·LIF, 기법별 MIF·LIF·SRG (clean vs shortcut)
2. **배경 효과 (주 판정)**
   - Δ = MIF(같은 배경 donor) − MIF(반대 배경 donor). 같은 배경 = `bg_same-*` 2조건 평균, 반대 배경 = `bg_opp-*` 2조건 평균 (각 조건 동일 가중).
     **양수 = 반대 배경 donor 가 예측을 더 떨어뜨림**
   - **주 지표: Random 순서 MIF 의 Δ** (scope = all). 기법별 Δ, class 조건별 Δ, aligned/conflicting 은 보조
   - 비교량: Δ_shortcut − Δ_clean (같은 arch·seed 쌍), arch 평균의 bootstrap 95% 구간
   - **보조 지표 Δ_cls** = MIF(class 같음) − MIF(class 다름), Random 순서 MIF, 배경 같음 / 반대 각각 계산.
     clean/shortcut × arch × seed 로 보고 (scope all / aligned / conflicting). **판정에는 쓰지 않는다**
3. **Grad-CAM↔RISE 등 순위 역전 (SRG 주, MIF 보조)** — 아래 "역전 판정 규칙"으로 센다
4. **donor 1장 잡음:** `random_K4` vs 기존 1장 (`outputs/faithfulness` 의 trainset) 의 순위 비교

### 해석 기준
**(2) 배경 효과 — 주 판정**
| 결과 | 판정 |
|---|---|
| Δ_shortcut − Δ_clean 이 **두 arch 모두 seed 3/3 양수** + arch 평균 bootstrap 95% 구간이 0 제외 | **지지**: shortcut 모델은 반대 배경 내용에 더 크게 반응 → Train-set 불안정의 원인은 채운 내용(배경) |
| 한 arch 만 위 조건 충족, 또는 seed 2/3 양수 | 부분 지지 |
| 그 밖 | 미지지 |

**(3) 역전 판정 규칙 (B2 와 같은 동점 처리)**
- 순위 대상 기법: gradcam, ig, rise (Random 제외, 기존 주 분석과 같음). 지표: −MIF, SRG
- 기법 쌍 차이 d 의 paired bootstrap 95% 구간 (기존 `method_pair_differences.csv` 와 같은 방식). **구간이 0 을 포함하면 동점(부호 0)**
- **기준 순위:** black/mean/blur/inpaint 4종의 다수결. 기법 쌍마다 구간이 0 을 제외한 같은 부호가 **4종 중 3종 이상**이면 그 부호가 기준.
  그렇지 않으면 그 쌍은 "기준 없음"으로 표시하고 역전 수에서 뺀다 (개수 보고)
- **확정 역전:** donor 조건에서 구간이 0 을 제외하고 부호가 기준과 반대
- **변별력 부족:** 조건마다 기법 간 SRG 차이(3기법 평균 SRG 의 최대 − 최소)를 보고한다. 이 값이 기존 baseline 4종의 같은 값 평균의
  **절반 미만**이면 그 조건(run × scope × 조건)은 "변별력 부족"으로 따로 표시하고 그 조건의 역전은 판정에서 뺀다
  (같은 배경·같은 class donor 는 비슷한 내용이 들어가 곡선이 평평해질 수 있기 때문)
- **주 판정 지표: SRG** (기존 역전이 SRG 12/12 run, MIF 5/12 run 이었음). **MIF 는 보조** (같은 규칙으로 계산·보고, 판정에는 안 씀)
- 판정 (scope = all, 12개 run): 변별력 부족을 뺀 뒤 확정 역전이 있는 run 수를 조건별로 센다.
  `bg_same-cls_same` 의 수가 두 반대 배경 조건 **각각보다 2개 이상 적으면** "같은 배경·같은 class donor 에서 역전 감소",
  아니면 "donor 조건에 따른 역전 차이 없음". 조건별로 센 run 수(분모)와 변별력 부족으로 빠진 run 수를 같이 적는다
- **판정 불가:** `bg_same-cls_same` 이 변별력 부족인 run 은 그 run 의 (3) 을 "판정 불가"로 표시하고 위 개수 비교에서 뺀다.
  판정 가능한 run 이 12개 중 6개 미만이면 (3) 전체를 **"판정 불가"** 로 보고한다 (역전 감소로 해석하지 않음)

**(4) donor 1장 잡음**
- `random_K4` 와 기존 1장에서 위와 같은 동점 처리. 기법 쌍 중 **두 쪽 모두 구간이 0 을 제외하면서 부호가 반대**인 쌍이 하나라도 있으면 "순위가 다른 run"
- 12개 중 **3개 이상**이면 "donor 1장 잡음이 순위를 바꿀 만큼 크다", 아니면 "1장 결과의 순위는 K=4 평균과 일치"

### 보조 분석 (이 문서 커밋 후 계산, 탐색)
- 기존 1장 donor 결과를 donor 의 사후 (배경, class) 조건으로 나눠 위 (1)(2) 를 계산. 조건과 test 그룹이 섞여 있고 칸별 표본이 ~200장이라 판정에 쓰지 않는다

### 실행 순서
1. `--make_donors_only` 로 donor 목록과 pool·재사용·학습 split 겹침 보고 (CPU)
2. smoke: 모델 1개(resnet18_rho095_seed0), `--limit 16`, 별도 폴더 (결과 해석 금지)
3. 본 실행: 12개, array `%4`
4. 분석 (CPU)

---

## 분석 B — 기존 결과 재계산 (CPU, 새 forward 없음, 모델 24개)
- 입력: `outputs/faithfulness_m6/<run>/auc.csv` (24개 run = resnet18/50 × ρ {0.5, 0.75, 0.95, 0.99} × seed 0–2, 기법 6개),
  `outputs/attributions/<run>/*.npy`, `outputs/h3/prep/test_masks.npz`
- clean/shortcut 비교(D, 배율)는 기존과 같은 ρ 0.95 vs 0.5. ρ 0.75·0.99 는 같은 양을 ρ 0.5 대비로 함께 보고
- 출력: `results/reanalysis/`

### B1. 점수 SD 분해
- run × scope × 기법마다 baseline 5종에 대한 SD(ddof=0): (a) Random 순서 MIF, (b) 기법별 MIF, (c) MRG = Random MIF − 기법 MIF
- shortcut/clean 배율을 arch·seed 별 표로 (ρ 0.75·0.99 도 ρ 0.5 대비 배율)
- 검증: (b) 가 기존 `results/analysis/score_variation.csv`(12개, 기법 4개)·`results/methods_ext/analysis/score_variation.csv` 와 일치 (허용 1e-9)

### B2. 동점 처리한 순위 역전
- 지표: MIF (주), SRG (보조). 기법: gradcam, ig, rise (주), 5개(+smoothgrad, lime) 보조. scope: all / aligned / conflicting
- 기법 쌍 차이의 paired bootstrap 95% 구간 (기존 7-3 과 같은 방식, aligned·conflicting 으로 확장). 구간이 0 을 포함하면 동점
- **확정 역전:** 두 baseline 모두에서 구간이 0 을 제외하면서 부호가 반대 → run × 기법 쌍별로 세어 기존 역전 수(`sign_changes_across_baselines`)와 나란히
- 동점 처리한 S: 동점 부호(0)를 넣은 Kendall τ-b 로 S 와 D = S_shortcut − S_clean 을 scope 별로 다시 계산.
  동점 패턴은 전체 표본 구간으로 고정하므로 **D 는 점추정만** 보고한다 (한계)
- 해석: 동점 처리 후 D 의 부호·크기와 확정 역전 수를 기존 값과 비교해 기술. 새 판정 기준은 두지 않는다 (기존 H2 판정을 바꾸지 않음)

### B3. 새 영역 attribution 비율 (연속값)
- 기법별로 patch 점수(patch 안 attribution 평균, faithfulness 와 같은 stable 정렬) 상위 20% = **39칸**
- 상위 비율 = 39칸 안의 새 픽셀 수 / 39칸 픽셀 수. 우연 수준 = 이미지 전체 새 픽셀 비율 (mask 평균)
- 보고: **lift = 평균 상위 비율 / 평균 우연 수준**, **차이 = 평균(상위 비율 − 우연 수준)**. 둘 다
- 묶음: 모델 유형(arch × ρ 4수준) × 기법 6개 × 그룹(4개 그룹, aligned, conflicting, all), seed 값 3개와 평균
- 검증: mask 파일명 순서 = test_xai800 = attribution meta (assert)
- 해석 (기술): arch × 기법마다 shortcut(ρ 0.95) 의 lift 가 clean 보다 낮은 seed 수, ρ 4수준에 따른 Spearman. Random 은 lift ≈ 1 이어야 함 (검사)

---

## 실행과 결과 해석

[Donor 대조 실행 명령](REPRODUCE.md#donor-대조)은 기본 평가 결과에서 donor 목록을 생성하는 단계부터 분석까지 연결한다. 위 사전 기준에서 센 순위 변화는 두 조건에서 기법 쌍 차이의 bootstrap 구간이 0을 제외하고 부호가 반대인 경우다. [결과 설명](../results/donor_control/README.md#donor-1장과-4장-평균)에서 이 판정에 따른 수와 평균 점수 순위 변화 수를 함께 확인할 수 있다.

## 출력
- `outputs/donor_control/<run>/{auc.csv, curves.npz, config.json}`, `outputs/donor_control/donors.csv` (git 제외)
- `results/donor_control/` — CSV, `README.md`(설정, 결과 요약, 한계), `figs/` (x = donor 조건, 기법별 SRG, clean/shortcut 패널, seed 점)
- `results/reanalysis/` — B1–B3 CSV, `README.md`, `figs/`
- `docs/PROGRESS.md` 에 소절 추가
- 코드: `src/donor_control.py`, `src/donor_analysis.py`, `src/reanalysis.py` (기존 스크립트는 수정하지 않음, `faithfulness.py` 함수 import 만)

## 한계 (미리 명시)
- donor pool 이 학습 split 을 포함 → 학습에 쓴 이미지가 donor 로 들어갈 수 있음 (비율 보고)
- 소수 pool(waterbird·land 189장, landbird·water 650장)은 이미지 간 donor 재사용이 많음
- bootstrap 구간은 고정된 모델·고정된 donor 에 조건부인 평가 이미지 불확실성이며 학습 seed 수준의 유의성이 아님
- 순위 대상이 기법 3개(쌍 3개)라 역전 수가 거칠다
- "class 같음/다름"은 donor 새가 지운 patch 에 들어가는지에 따라 효과가 달라짐 (새 위치는 이미지마다 다름)
