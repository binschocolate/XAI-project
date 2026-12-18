# 실험 결과

최종 논문에 사용한 표와 그림의 입력 파일을 아래에 정리했습니다. 그림 링크는 Git에 보관한 원본 또는 분석용 그림으로 연결됩니다.

| 논문 | 결과 | 파일 |
|---|---|---|
| 표 1 | 24개 모델의 정확도, worst-group accuracy, SRI | [ResNet-18 주 비교](resnet18/sri_runs.csv), [ResNet-50 주 비교](resnet50/sri_runs.csv), [ρ = 0.75·0.99의 run별 지표](rho_levels/models/) |
| 그림 1 | ρ 수준별 bird lift | [집계 CSV](reanalysis/b3_lift.csv), [분석용 그림](reanalysis/figs/fig_b3_lift.png) |
| 그림 2 | ResNet-18 ρ = 0.99의 attribution 사례 | [전체 사례 그림](rho_levels/figs/vis_resnet18_rho099_seed0.png) |
| 표 2 | baseline별 평균 MIF, 순위 비교, OOD AUROC와 cosine | [MIF 및 MRG](analysis/faith_auc.csv), [baseline별 순위](analysis/sensitivity.csv), [25% 마스킹 OOD 요약](baseline_ood/summary_fraction025.csv) |
| 표 3–4 | Seed별 순위 민감도 차이 D와 aligned 그룹의 MRG | [D 집계](reanalysis/b2_D.csv), [그룹별 MRG](analysis/faith_auc.csv) |
| 그림 3 | baseline별 MIF·MRG 표준편차의 ρ = 0.5 대비 배율 | [배율 CSV](reanalysis/b1_ratio.csv), [분석용 그림](reanalysis/figs/fig_b1_sd_ratio.png) |
| 그림 4 | 25% 마스킹 전후 원래 예측 클래스의 확률 | [그룹별 결과](baseline_ood/ood_all.csv), [그룹별 그림](baseline_ood/figs/fig_ptarget_by_group.png) |
| 그림 5a | Clean 모델에서 자연 배경 교체 대비 baseline 채우기의 예측 변화 | [H3-1 실험 A](h3/expA.csv) |
| 그림 5b | Donor 배경 효과의 shortcut–clean 차이 | [차이 및 95% 구간](donor_control/bg_paired.csv), [실험 설명](donor_control/README.md) |
| §5.2–5.3 | 동점 처리 후 확정 순위 역전, ρ 수준별 경향, 5개 기법 비교 | [확정 역전](reanalysis/b2_reversals.csv), [ρ 수준별 분석](rho_levels/README.md), [기법 확장](methods_ext/README.md) |
| §5.5 | Donor 1장과 4장 평균, 마스킹 적응, ROAR | [Donor 기법별 점수](donor_control/cond_scores.csv), [확정 역전 비교](donor_control/noise_k4.csv), [마스킹 적응](finetune_r50/README.md), [ROAR](roar/README.md) |

[H3 보조 결과](h3/README.md)에는 배경을 가리키는 설명을 사용한 실험 B와, 두 모델 모두 반응이 작은 patch를 비교한 H3-2도 포함됩니다.

학습 체크포인트, 전체 attribution map, 일부 이미지별 마스킹 곡선은 실행 환경에 보관했습니다. [실행 방법](../docs/REPRODUCE.md)에서 필요한 입력과 생성 경로를 확인할 수 있습니다.
