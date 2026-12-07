# 실험 A 요약 (자동 생성, 사전 기준: docs/DONOR_CONTROL_DESIGN.md)

## (2) 배경 효과 — 주 판정: Random 순서 MIF 의 Δ_shortcut − Δ_clean (scope = all)

| arch | seed 별 diff | 양수 seed | arch 평균 [95%] |
|---|---|---|---|
| resnet18 | +0.1047, +0.1015, +0.1243 | 3.0/3.0 | +0.1101 [+0.0959, +0.1250] |
| resnet50 | +0.0669, +0.0680, +0.0683 | 3.0/3.0 | +0.0677 [+0.0545, +0.0817] |

**판정: 지지** (지지 = 두 arch 모두 seed 3/3 양수 + arch 평균 구간 하한 > 0; 부분 = 한 arch 만 충족 또는 두 arch 모두 seed 2/3 이상 양수)

보조 — Δ (clean / shortcut, seed 평균), Random 순서 MIF:

```
                               delta_bg  delta_cls_bgsame  delta_cls_bgopp
arch     model    scope                                                   
resnet18 clean    aligned       -0.0021            0.2484           0.2333
                  all            0.0014            0.2305           0.2258
                  conflicting    0.0050            0.2126           0.2183
         shortcut aligned        0.2445            0.1249           0.1739
                  all            0.1116            0.0701           0.0954
                  conflicting   -0.0214            0.0152           0.0170
resnet50 clean    aligned       -0.0058            0.2431           0.2270
                  all            0.0018            0.2333           0.2246
                  conflicting    0.0094            0.2236           0.2222
         shortcut aligned        0.2268            0.1417           0.1881
                  all            0.0695            0.0997           0.1142
                  conflicting   -0.0877            0.0578           0.0403
```

## (3) 역전 — SRG (주), scope = all

- 판정 가능 run (같은 배경·같은 class 가 변별력 충분): 0/12
- 확정 역전이 있는 run 수 / 센 run 수: bg_same-cls_same 0/0, bg_same-cls_diff 0/0, bg_opp-cls_same 0/0, bg_opp-cls_diff 0/0, random_K4 0/0
- 변별력 부족 run 수: trainset 0, bg_same-cls_same 12, bg_same-cls_diff 0, bg_opp-cls_same 9, bg_opp-cls_diff 0, random_K4 0
- 참고: 기존 1장(trainset) 확정 역전 run 6/12

**판정 (주): 판정 불가 (같은 배경·같은 class 조건이 변별력 부족인 run 이 많음)**

## (3) 역전 — MIF (보조), scope = all

- 판정 가능 run (같은 배경·같은 class 가 변별력 충분): 0/12
- 확정 역전이 있는 run 수 / 센 run 수: bg_same-cls_same 0/0, bg_same-cls_diff 0/0, bg_opp-cls_same 0/0, bg_opp-cls_diff 0/0, random_K4 0/0
- 변별력 부족 run 수: trainset 0, bg_same-cls_same 12, bg_same-cls_diff 0, bg_opp-cls_same 9, bg_opp-cls_diff 0, random_K4 0
- 참고: 기존 1장(trainset) 확정 역전 run 3/12

**판정 (보조): 판정 불가 (같은 배경·같은 class 조건이 변별력 부족인 run 이 많음)**

## (4) donor 1장 잡음: random_K4 vs 기존 1장 (scope = all)

- SRG: 순위가 다른 run 0/12 → 1장 결과의 순위는 K=4 평균과 일치
- MIF: 순위가 다른 run 0/12 → 1장 결과의 순위는 K=4 평균과 일치

## 보조 (탐색, 판정 안 함): 기존 1장 donor 사후 분해 — Random MIF Δ_bg (seed 평균)

```
arch      model     scope      
resnet18  clean     aligned        0.0270
                    all            0.0266
                    conflicting   -0.0143
          shortcut  aligned        0.2441
                    all            0.1657
                    conflicting   -0.0196
resnet50  clean     aligned        0.0060
                    all            0.0184
                    conflicting    0.0122
          shortcut  aligned        0.2130
                    all            0.1417
                    conflicting   -0.0681
```

## donor 중 학습 split 비율 (model 평균)

```
cond      bg_opp-cls_diff  bg_opp-cls_same  bg_same-cls_diff  bg_same-cls_same  existing1  random_K4
model                                                                                               
clean               0.582            0.580             0.579             0.577      0.287      0.281
shortcut            0.206            0.202             0.201             0.200      0.271      0.282
```
