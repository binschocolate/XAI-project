# Train-set donor 대조 실험

Train-set baseline은 마스킹한 patch를 다른 Waterbirds 이미지의 같은 위치 픽셀로 채웁니다. 이 실험에서는 donor의 배경과 새 클래스가 평가 이미지와 일치하는지를 조절해, 채운 내용에 따라 예측 유지가 얼마나 달라지는지 확인했습니다.

2026-12-07 ariel에서 ResNet-18·50의 clean(ρ = 0.50)·shortcut(ρ = 0.95) 모델 12개를 평가했습니다. 평가 이미지는 네 그룹에서 200장씩 뽑은 800장입니다. [사전 설계](../../docs/DONOR_CONTROL_DESIGN.md) · [실행 명령](../../docs/REPRODUCE.md#donor-대조)

## 평가 조건

Waterbirds train+val 5,994장에서 이미지당 조건별 donor 네 장을 뽑았습니다. 조건은 배경 일치·불일치와 클래스 일치·불일치를 조합한 네 가지, 그리고 두 속성을 제한하지 않은 `random_K4`입니다. donor별로 계산한 MIF·LIF 점수를 평균했습니다. Grad-CAM, IG, RISE와 무작위 제거 순서의 attribution은 기본 평가에서 가져왔습니다.

기존 donor 1장 조건을 다시 실행했을 때 기존 Train-set MIF AUC와 일치했습니다. 95% 구간은 모델과 donor를 고정하고 평가 이미지를 네 그룹 안에서 복원추출하는 층화 bootstrap 2,000회로 계산했습니다.

## Donor 배경과 클래스

무작위 제거 순서에서 Δbg는 배경이 일치하는 donor의 평균 MIF에서 배경이 불일치하는 donor의 평균 MIF를 뺀 값입니다. 클래스 일치 조건과 불일치 조건에는 같은 가중치를 적용했습니다.

| 모델 구조 | Clean Δbg | Shortcut Δbg | Shortcut − clean [95% 구간] |
|---|---:|---:|---:|
| ResNet-18 | +0.001 | +0.112 | +0.110 [0.096, 0.125] |
| ResNet-50 | +0.002 | +0.070 | +0.068 [0.055, 0.082] |

두 모델 구조 모두 세 seed에서 shortcut–clean 차이가 양수였습니다. 전체 차이는 주로 aligned 그룹에서 나왔습니다. Donor 클래스가 일치할 때의 MIF 증가는 clean에서 약 0.23, shortcut에서 약 0.07–0.11이었습니다. [배경·클래스 효과 CSV](bg_effect.csv) · [대응 비교와 구간](bg_paired.csv)

같은 배경·같은 클래스 조건에서는 12개 run 모두 기법 간 SRG 차이가 사전에 정한 변별력 기준을 넘지 못했습니다. 따라서 배경과 클래스를 맞추면 순위 역전이 줄어드는지는 판정할 수 없었습니다. [순위 역전과 변별력 CSV](reversal_runs.csv)

## Donor 1장과 4장 평균

| 지표 | 800장 평균 점수로 정렬했을 때 순위가 바뀐 run | 95% 구간 기준 확정 역전이 있는 run |
|---|---:|---:|
| MIF | 4/12 | 0/12 |
| SRG | 0/12 | 0/12 |

평균 MIF 순위가 달라진 네 run에서는 모두 RISE가 앞서던 순서가 Grad-CAM이 앞서는 순서로 바뀌었습니다. 확정 역전은 같은 기법 쌍의 점수 차이 95% 구간이 donor 1장과 4장 평균 조건에서 모두 0을 제외하고, 두 차이의 부호가 반대일 때 셌습니다. 이 비교에서 MIF와 SRG 모두 그 기준을 충족한 run이 없었습니다. [조건별 점수 CSV](cond_scores.csv) · [기법 쌍별 구간](pair_signs.csv) · [확정 역전 비교](noise_k4.csv)

자동 생성된 [실행 요약](summary.md)의 ‘순위가 다른 run’은 위 표의 확정 역전 열을 가리킵니다.

## 해석 범위

Donor 이미지의 새도 채움에 포함되므로 배경 효과를 완전히 분리하기 어렵습니다. 통제 조건에 사용한 donor 중 모델의 학습 split에 포함된 비율도 clean 약 0.58, shortcut 약 0.20으로 달랐습니다. Bootstrap 구간은 선택된 평가 이미지에 따른 불확실성을 반영합니다. 다른 donor 집합을 반복 추출했을 때의 순위 변동은 이 실험에서 측정하지 않았습니다. [Donor 구성과 학습 split 중복](donor_train_overlap.csv)

[Donor 표본 구성](donors_report.csv), [검증 보고서](validation_report.md), [배경 효과 그림](figs/fig_bg_delta.png), [조건별 SRG 그림](figs/fig_srg_by_donor.png)은 이 디렉터리에 있습니다. 이미지별 AUC와 곡선은 ariel의 `outputs/donor_control/`에 보관했습니다.
