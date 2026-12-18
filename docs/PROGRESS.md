# 실험 진행 기록

2026-12-07 donor 대조와 24개 모델의 재분석까지 완료했습니다. 최종 논문에 사용한 결과는 [결과 인덱스](../results/README.md)에 모았습니다. 초기 가설과 당시 검토한 설정은 [프로젝트 계획](PROJECT_PLAN.md)에 기록되어 있습니다.

## 설계 변경

- 학습 이미지에서 클래스와 배경의 일치 비율을 ρ = 0.50과 0.95로 설정해 비교를 시작했습니다. 이후 ρ = 0.75와 0.99를 추가해 배경 의존도에 따른 경향을 봤습니다. 학습 세트의 크기 1,678장과 클래스별 개수는 각 ρ에서 같게 유지했습니다. [ρ 수준 실험 설계](RHO_LEVELS_DESIGN.md)
- Faithfulness 주 분석에는 ariel에서 실행한 설정을 사용했습니다. 14×14 grid에서 4개 patch씩 가리고, 원본 이미지에서 예측한 클래스의 확률을 기록했습니다. Mean은 Waterbirds train+val 평균색, Blur는 σ = 8, Inpaint는 push-pull 확산, Train-set은 이미지마다 고정한 donor 한 장입니다. [실행 방법](REPRODUCE.md#기본-평가)
- 전체 이미지의 순위 민감도와 aligned·conflicting 그룹의 순위 민감도를 각각 집계했습니다. 후속 분석에서는 기법 쌍 점수 차이의 bootstrap 구간을 사용해 확정 역전을 셌습니다. [재분석 결과](../results/reanalysis/README.md)
- 마스킹 OOD를 25% 무작위 patch 제거에서 측정했습니다. 자연 배경 교체와 donor 대조는 별도 실험으로 진행했습니다. [H3 설계](H3_DESIGN.md) · [Donor 설계](DONOR_CONTROL_DESIGN.md)

## 주요 실행

| 날짜 | 작업 | Slurm job | 결과·기록 |
|---|---|---|---|
| 11/16–17 | ResNet-18·50 학습 및 SRI 검증 | 220260, 220467 | [R18](../results/resnet18/README.md), [R50](../results/resnet50/README.md) |
| 11/19 | ariel에서 12개 체크포인트 검증 및 attribution 생성 | 495072, 495107, 495108, 495185 | Seraph와 테스트 예측 일치율 99.4–99.9%. ariel에서 계산한 평가 결과는 같은 환경의 예측값을 사용했습니다. |
| 11/19–21 | 12개 모델의 faithfulness 평가와 민감도 분석 | 495236, 495252 | [Faithfulness](../results/faithfulness/README.md), [주 분석](../results/analysis/README.md) |
| 11/23 | Baseline별 OOD 측정 | 498742, 498743 | [OOD 결과](../results/baseline_ood/README.md) |
| 11/23–24 | 마스킹 적응 추가 학습과 ROAR | 498763, 499566, 499570 | [R18 적응](../results/finetune/README.md), [R18·R50 적응 비교](../results/finetune_r50/README.md), [ROAR](../results/roar/README.md) |
| 11/24 | 자연 배경 교체 및 H3 후속 실험 | 499638, 499649, 499669 | [H3 결과](../results/h3/README.md) |
| 11/25 | SmoothGrad·LIME 확장 및 ρ = 0.75·0.99 추가 | 501641, 501850 | [기법 확장](../results/methods_ext/README.md), [ρ 수준별 결과](../results/rho_levels/README.md) |
| 12/07 | Donor 통제 실험과 24개 모델 재분석 | 514468, 514537 | [Donor 결과](../results/donor_control/README.md), [점수 변동·확정 역전·bird lift](../results/reanalysis/README.md) |

## 실행 중 확인한 사항

- ariel에서는 WILDS Waterbirds를 Hugging Face 배포본으로 준비했습니다. 팀의 split CSV와 이미지 파일명·클래스·배경을 대조했습니다.
- 평가 이미지 일부로 동작을 확인할 때는 attribution 행을 이미지 번호 대신 파일명으로 맞춥니다. 이 경로를 수정한 뒤 ResNet-50 마스킹 적응 테스트가 통과했습니다.
- Donor 1장과 4장 평균을 비교했을 때 MIF 점추정 순위는 4/12에서 달랐습니다. MIF·SRG의 확정 역전은 각각 0/12였습니다. [Donor 비교 기준과 결과](../results/donor_control/README.md#donor-1장과-4장-평균)
