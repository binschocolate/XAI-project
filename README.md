# Masking Baseline Sensitivity of XAI Evaluation under Shortcut Reliance

설명 및 신뢰가능한 AI Team 6의 텀프로젝트입니다. Waterbirds 분류 모델이 배경에 의존할수록, 이미지 일부를 가릴 때 사용하는 masking baseline의 선택이 XAI 평가를 얼마나 흔드는지 조사했습니다.

학습 이미지에서 새의 클래스와 배경이 일치하는 비율 `ρ`를 0.50, 0.75, 0.95, 0.99로 설정했습니다. ResNet-18과 ResNet-50을 각 조건과 seed 3개에서 학습해 총 24개 모델을 만들었습니다. 평가에는 네 그룹에서 200장씩 뽑은 800장과 다섯 가지 masking baseline을 사용했습니다. 주 비교는 Grad-CAM, Integrated Gradients, RISE의 순위이며, SmoothGrad와 LIME을 추가해 결과를 확인했습니다. 무작위 제거 순서는 대조군으로 사용했습니다.

## 주요 결과

- 배경 의존도가 높은 모델에서 여러 기법의 MIF 점수가 baseline에 따라 더 크게 움직였습니다. 같은 baseline의 무작위 제거 점수로 보정한 MRG에서는 이 증가가 대체로 줄었습니다.
- 전체 800장에서는 순위 민감도가 일관되게 증가하지 않았습니다. 새와 배경이 같은 클래스를 가리키는 aligned 그룹에서는 두 모델 구조 모두에서 shortcut 모델의 순위가 더 민감했습니다.
- 25% 무작위 마스킹에서 측정한 OOD AUROC의 순서는 관찰된 순위 역전을 설명하지 못했습니다. Donor 대조에서는 배경이 일치할 때 shortcut 모델의 예측이 더 잘 유지됐습니다. 배경을 맞추면 순위 역전이 줄어드는지는 판정할 수 없었습니다.

## 결과와 실행

- [논문 표·그림에 대응하는 결과 파일](results/README.md)
- [데이터 준비, 학습, faithfulness 평가 및 후속 실험 실행](docs/REPRODUCE.md)
- [설계 변경과 주요 실행 기록](docs/PROGRESS.md)
