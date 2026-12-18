# 실험 실행 방법

[저장된 결과](../results/README.md)는 Git에서 바로 확인할 수 있습니다. 아래 명령은 저장소 루트에서 실행하며, 학습과 GPU 평가를 다시 돌릴 때 사용하는 새 결과 경로를 포함합니다. 원래 실험의 체크포인트와 일부 이미지별 출력은 팀 서버에 보관했습니다.

## 환경과 데이터

논문 실험은 PyTorch와 Slurm GPU 노드(RTX A5000 또는 RTX 3090)를 사용했습니다. Seraph GPU 노드에서는 [환경 설정 스크립트](../scripts/setup_env.sh)로 Python 3.10 기반 `xai` 환경을 만들 수 있습니다. 다른 환경에서는 CUDA에 맞는 PyTorch와 torchvision을 설치한 후 `python -m pip install -r requirements.txt`를 실행합니다. LIME에는 scikit-image와 scikit-learn이 필요하며, OOD 분석에도 scikit-learn을 사용합니다.

Waterbirds 루트 디렉터리를 `DATA_DIR`로 지정합니다. 이 디렉터리에는 `metadata.csv`와 이미지가 있어야 합니다. Seraph에서의 데이터 배치 방식은 [데이터 준비](DATASET.md)를 참고하세요. 실험에 사용한 `splits/` CSV가 Git에 포함되어 있습니다.

```bash
export DATA_DIR=/path/to/waterbird_complete95_forest2water2
test -f "$DATA_DIR/metadata.csv"
```

Seraph GPU 노드에서 팀의 데이터 tar를 쓰는 경우에는 `source scripts/stage_data.sh`가 `DATA_DIR`을 설정합니다.

## 모델 학습과 SRI

주 비교는 두 모델 구조와 ρ = 0.50·0.95에서 seed 0–2를 사용한 12개 모델입니다. 아래 Bash 배열은 이어지는 평가 명령에서도 사용합니다. 기존 체크포인트를 사용하는 경우 해당 파일을 `models/<run>/final.pt`에 둡니다. `check_ckpts.py`는 체크포인트를 현재 데이터에서 평가해 `metrics_ariel.json`을 생성합니다.

```bash
main_runs=()
clean_runs=()
for arch in resnet18 resnet50; do
  for seed in 0 1 2; do
    for rho in 0.50 0.95; do
      tag=${rho#0.}
      main_runs+=("${arch}_rho0${tag}_seed${seed}")
    done
    clean_runs+=("${arch}_rho050_seed${seed}")
  done
done
```

체크포인트를 새로 학습하려면 아래 명령을 실행합니다.

```bash
for arch in resnet18 resnet50; do
  for rho in 0.50 0.95; do
    for seed in 0 1 2; do
      python src/train.py --data_dir "$DATA_DIR" --arch "$arch" \
        --rho "$rho" --seed "$seed" --out_dir models
    done
  done
done
```

공식 test set 5,794장에서 정확도와 SRI를 평가합니다.

```bash
python src/check_ckpts.py --data_dir "$DATA_DIR" --runs "${main_runs[@]}"
```

Seraph의 [기존 Slurm 스크립트](../scripts/train.sbatch)는 ρ = 0.50·0.95를 구조별로 제출할 수 있습니다. `ARCH=resnet18 sbatch scripts/train.sbatch`와 `ARCH=resnet50 sbatch scripts/train.sbatch`를 사용합니다. 출력은 Seraph의 `/data/$USER/results/XAI-project/models/`에 저장됩니다. 이 출력의 체크포인트를 사용하려면 아래 명령과 같은 `models/<run>/final.pt` 경로에서 읽을 수 있게 준비합니다.

## 기본 평가

다섯 baseline은 Black, Mean, Blur, Inpaint, Train-set입니다. 설명 대상은 각 원본 이미지에서 모델이 예측한 클래스입니다. `splits/test_xai800.csv`의 800장에서 14×14 grid, 4 patch 간격으로 MIF·LIF 곡선을 계산합니다.

```bash
python src/attribution.py --data_dir "$DATA_DIR" --runs "${main_runs[@]}" \
  --methods gradcam ig rise random
python src/faithfulness.py --data_dir "$DATA_DIR" --runs "${main_runs[@]}"
python src/analysis_stage7_9.py
```

Attribution은 `outputs/attributions/`, 이미지별 AUC와 곡선은 `outputs/faithfulness/`, 분석 CSV는 `outputs/analysis/`에 저장됩니다.

## ρ 네 수준과 5개 기법

ρ = 0.75·0.99의 학습 split도 Git에 포함되어 있습니다. 추가 모델 12개를 학습한 후 전체 24개 모델에 대해 SmoothGrad와 LIME을 포함한 attribution 및 faithfulness를 계산합니다.

```bash
extra_runs=()
for arch in resnet18 resnet50; do
  for rho in 0.75 0.99; do
    tag=${rho#0.}
    for seed in 0 1 2; do
      extra_runs+=("${arch}_rho0${tag}_seed${seed}")
      python src/train.py --data_dir "$DATA_DIR" --arch "$arch" \
        --rho "$rho" --seed "$seed" --out_dir models
    done
  done
done

python src/check_ckpts.py --data_dir "$DATA_DIR" --runs "${extra_runs[@]}"
full_runs=("${main_runs[@]}" "${extra_runs[@]}")
python src/attribution.py --data_dir "$DATA_DIR" --runs "${full_runs[@]}" \
  --methods gradcam ig rise random smoothgrad lime
python src/faithfulness.py --data_dir "$DATA_DIR" --runs "${full_runs[@]}" \
  --methods gradcam ig rise random smoothgrad lime --out_root outputs/faithfulness_m6
python src/dose_response.py
```

`outputs/faithfulness_m6/`와 아래 H3 준비 단계에서 생성하는 `outputs/h3/prep/test_masks.npz`가 있으면, 점수 변동, 확정 역전, bird lift를 CPU에서 다시 집계할 수 있습니다.

```bash
python src/reanalysis.py --out outputs/reanalysis/tables
```

## 마스킹 OOD와 배경 교체

주 비교 모델 12개와 ImageNet으로 사전학습한 ResNet-50을 사용해 마스킹 OOD를 측정합니다. 논문의 표와 그림은 25% 제거 조건을 사용합니다.

```bash
python src/baseline_ood.py --data_dir "$DATA_DIR" \
  --runs "${main_runs[@]}" imagenet_resnet50
```

CSV와 이미지별 측정 값은 `outputs/baseline_ood/`에 저장됩니다. [OOD 그림 생성 스크립트](../src/plot_baseline_ood.py)는 `results/baseline_ood/`에 직접 쓰므로, 그림을 새로 생성할 때는 별도 복제본에서 실행합니다.

H3에는 Waterbirds 이미지와 파일 경로가 대응되는 CUB-200-2011 segmentation 마스크가 필요합니다. `SEG_DIR`에 `segmentations/` 디렉터리의 경로를 지정하고, 먼저 기본 평가에서 clean 모델의 attribution을 생성합니다.

```bash
export SEG_DIR=/path/to/segmentations
test -d "$SEG_DIR"
python src/h3_prepare.py --data_dir "$DATA_DIR" --seg_dir "$SEG_DIR"

for arch in resnet18 resnet50; do
  for seed in 0 1 2; do
    python src/h3_experiment.py --data_dir "$DATA_DIR" --arch "$arch" --seed "$seed"
  done
done

python src/faithfulness.py --data_dir "$DATA_DIR" --runs "${clean_runs[@]}" \
  --attr_root outputs/h3/oracle_attr --methods bird background random \
  --out_root outputs/h3/oracle_faith
python src/h3_analysis.py
```

논문 그림 5a의 배경 교체 결과는 `outputs/h3/analysis/expA.csv`에 저장됩니다. H3-1 실험 B와 H3-2도 같은 분석 명령에서 집계합니다.

## Donor 대조

기본 평가에서 생성한 12개 모델의 `outputs/attributions/<run>/`와 `outputs/faithfulness/<run>/auc.csv`를 사용합니다. 먼저 donor 목록을 만들고, GPU에서 평가한 뒤 CPU에서 집계합니다.

```bash
python src/donor_control.py --data_dir "$DATA_DIR" --make_donors_only
python src/donor_control.py --data_dir "$DATA_DIR" --runs "${main_runs[@]}"
python src/donor_analysis.py --out outputs/donor_control/tables
```

[Donor 결과 설명](../results/donor_control/README.md)에서 `cond_scores.csv`의 점추정 비교와 `noise_k4.csv`의 확정 역전 기준을 확인할 수 있습니다.

## 추가 점검

마스킹 적응은 [추가 학습 코드](../src/finetune_masking.py)에서 run별 `control`과 `maskadapt` 체크포인트를 만든 뒤, 같은 평가를 반복합니다. 새 attribution으로 평가하는 설정과 기존 순서를 고정하는 설정은 [마스킹 적응 결과](../results/finetune_r50/README.md)에 정리했습니다. ROAR는 [재학습 코드](../src/roar.py)와 [분석 코드](../src/roar_analysis.py)를 사용합니다. train split의 attribution과 평가 이미지의 attribution이 필요하며, 제거 비율과 재학습 설정은 [ROAR 결과](../results/roar/README.md)에 설명되어 있습니다.
