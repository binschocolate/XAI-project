"""실험 A: Train-set donor 통제 (설계: docs/DONOR_CONTROL_DESIGN.md). GPU.

Train-set baseline 의 donor(지운 자리를 채우는 다른 이미지)를 (배경 장소, 새 class) 로 통제해서 faithfulness 곡선을 다시 잰다.
곡선·patch 순서·점수 계산은 src/faithfulness.py 함수를 그대로 쓴다 (기존 스크립트는 수정하지 않음).

donor 조건 (test 이미지 (y, place) 기준, 이미지당 K 장)
  bg_same-cls_same (y, p) / bg_same-cls_diff (1−y, p) / bg_opp-cls_same (y, 1−p) / bg_opp-cls_diff (1−y, 1−p)
  random_K4 = pool 전체에서 무작위 (기존 방식, 장 수만 K)
  pool = Waterbirds train+val (metadata split 0·1, 5,994장) = 기존 Train-set baseline 과 같음
  한 이미지 안에서는 중복 없이, 이미지 간에는 독립 추출 (소수 pool 은 재사용)
검증용: 기존 1장 donor (faithfulness.py load_trainset_fills, seed 0) 로도 한 번 돌려서 기존 trainset AUC 와 비교 (existing1_check.csv)

출력
  outputs/donor_control/donors.csv, donors_report.csv, donor_train_overlap.csv, donors_existing1.csv   (--make_donors_only 로 먼저 생성)
  outputs/donor_control/<run>/auc.csv      이미지 × method × cond × donor(k): mif_auc, lif_auc, srg, p_orig, p_full_donor
  outputs/donor_control/<run>/curves.npz   mif / lif (n_img, n_method, n_cond, K, n_point)
  outputs/donor_control/<run>/existing1_check.csv, config.json

사용
  python src/donor_control.py --data_dir $DATA_DIR --make_donors_only
  python src/donor_control.py --data_dir $DATA_DIR --runs resnet18_rho095_seed0 --limit 16 --out_root outputs/donor_control_smoke
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from attribution import load_model
from common import IMAGENET_MEAN, IMAGENET_STD, WaterbirdsDataset, get_transform, set_seed
from faithfulness import auc, keep_masks, patch_orders, score

REPO = Path(__file__).resolve().parent.parent
METHODS = ["gradcam", "ig", "rise", "random"]
CONDS = ["bg_same-cls_same", "bg_same-cls_diff", "bg_opp-cls_same", "bg_opp-cls_diff", "random_K4"]
RUNS12 = [f"resnet{a}_rho{r}_seed{s}" for a in (18, 50) for r in ("050", "095") for s in range(3)]


def load_pool(data_dir):
    meta = pd.read_csv(Path(data_dir) / "metadata.csv")
    return meta[meta.split.isin([0, 1])].reset_index(drop=True)  # 기존 load_trainset_fills 와 같은 pool·순서


# ----------------------------------------------------------------------------- donor 목록
def make_donors(data_dir, split_csv, K, seed, out):
    pool = load_pool(data_dir)
    test = pd.read_csv(split_csv)
    py, pp = pool.y.values, pool.place.values
    cand = {(y, p): np.where((py == y) & (pp == p))[0] for y in (0, 1) for p in (0, 1)}
    rng = np.random.default_rng(seed)
    rows = []
    for c in CONDS:
        for i, (y, p) in enumerate(zip(test.y.values, test.place.values)):
            if c == "random_K4":
                cd = np.arange(len(pool))
            else:
                dy = y if c.endswith("cls_same") else 1 - y
                dp = p if c.startswith("bg_same") else 1 - p
                cd = cand[(dy, dp)]
            for k, j in enumerate(rng.choice(cd, K, replace=False)):
                rows.append(dict(attr_idx=i, img_filename=test.img_filename[i], y=int(y), place=int(p), cond=c, k=k,
                                 pool_idx=int(j), donor_filename=pool.img_filename[j], donor_y=int(py[j]),
                                 donor_place=int(pp[j]), donor_bg_same=int(pp[j] == p), donor_cls_same=int(py[j] == y)))
    don = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    don.to_csv(out / "donors.csv", index=False)

    # 기존 1장 donor (faithfulness.load_trainset_fills 와 같은 추출) — 사후 조건 분해·재현 검사용
    pick = np.random.default_rng(0).choice(len(pool), len(test), replace=False)
    ex = pd.DataFrame(dict(attr_idx=np.arange(len(test)), img_filename=test.img_filename, y=test.y, place=test.place,
                           pool_idx=pick, donor_filename=pool.img_filename.values[pick], donor_y=py[pick],
                           donor_place=pp[pick]))
    ex["donor_bg_same"] = (ex.donor_place == ex.place).astype(int)
    ex["donor_cls_same"] = (ex.donor_y == ex.y).astype(int)
    ex["posthoc_cond"] = np.where(ex.donor_bg_same == 1, "bg_same", "bg_opp") + "-" + \
        np.where(ex.donor_cls_same == 1, "cls_same", "cls_diff")
    ex.to_csv(out / "donors_existing1.csv", index=False)

    # pool 크기·재사용 보고 (조건 × test 그룹)
    rep = []
    for (c, y, p), d in don.groupby(["cond", "y", "place"]):
        use = d.pool_idx.value_counts()
        rep.append(dict(cond=c, test_y=y, test_place=p, test_group=y * 2 + p, n_draws=len(d),
                        donor_y=d.donor_y.iloc[0] if c != "random_K4" else "any",
                        donor_place=d.donor_place.iloc[0] if c != "random_K4" else "any",
                        pool_size=len(pool) if c == "random_K4" else len(cand[(d.donor_y.iloc[0], d.donor_place.iloc[0])]),
                        n_unique_donors=len(use), max_reuse=int(use.max()), mean_reuse=round(float(use.mean()), 2)))
    rep = pd.DataFrame(rep)
    rep.to_csv(out / "donors_report.csv", index=False)

    # donor 중 각 run 의 학습 split 에 속한 비율
    ov = []
    for r in RUNS12:
        _, rho, s = r.split("_")
        tr = set(pd.read_csv(REPO / "splits" / f"train_{rho}_{s}.csv").img_filename)
        for c, d in list(don.groupby("cond")) + [("existing1", ex)]:
            ov.append(dict(run=r, cond=c, n=len(d), frac_in_train_split=float(d.donor_filename.isin(tr).mean())))
    pd.DataFrame(ov).to_csv(out / "donor_train_overlap.csv", index=False)
    print(rep.to_string(index=False))
    print(pd.DataFrame(ov).pivot(index="run", columns="cond", values="frac_in_train_split").round(3).to_string())
    return don, ex


# ----------------------------------------------------------------------------- forward
def load_pix(df, col, data_dir, num_workers):
    """df[col] 파일들 -> uint8 (n,3,224,224) 픽셀 (모델 입력과 같은 전처리)"""
    d = pd.DataFrame({"img_filename": df[col].values, "y": 0, "place": 0})
    dl = DataLoader(WaterbirdsDataset(d, data_dir, get_transform()), batch_size=128, num_workers=num_workers)
    mean, std = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return torch.cat([((x * std + mean).clamp(0, 1) * 255).round().to(torch.uint8) for x, _, _, _ in dl])


def run_one(run, args, test, xs_pix, don, ex, dpix, d_index, device, mean, std):
    out = Path(args.out_root) / run
    if (out / "auc.csv").exists() and not args.overwrite:
        print(f"[{run}] auc.csv exists, skip (--overwrite 로 다시)", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = load_model(run, args.ckpt_root, device)
    adir = Path(args.attr_root) / run
    ameta = pd.read_csv(adir / "meta.csv")
    row = pd.Index(ameta.img_filename).get_indexer(test.img_filename)
    assert (row >= 0).all()
    ameta = ameta.iloc[row].reset_index(drop=True)
    attrs = {m: np.load(adir / f"{m}.npy", mmap_mode="r") for m in METHODS}

    grid, n_patch = args.grid, args.grid * args.grid
    ks = list(range(0, n_patch + 1, args.step_patches))
    if ks[-1] != n_patch:
        ks.append(n_patch)
    x = np.array(ks) / n_patch
    nI, nM, nC, K, nP = len(test), len(METHODS), len(CONDS), args.K, len(ks)
    mif = np.zeros((nI, nM, nC, K, nP), np.float32)
    lif = np.zeros_like(mif)
    ex_mif = np.zeros((nI, nM, nP), np.float32)
    don_ix = don.set_index(["attr_idx", "cond", "k"]).donor_filename
    ex_ix = ex.set_index("attr_idx").donor_filename

    def curves(xp, keep, fill, target):
        filled = xp * keep + (1 - keep) * fill
        return score(model, (filled - mean) / std, target, args.chunk, not args.no_amp).cpu().numpy().reshape(nM, 2, nP)

    for i in range(nI):
        ai = int(test.attr_idx[i])
        xp = xs_pix[i].to(device).float() / 255
        target = int(ameta.target[i])
        orders = []
        for m in METHODS:
            o_mif, o_lif = patch_orders(attrs[m][row[i]], grid)
            orders += [o_mif, o_lif]
        keep = keep_masks(orders, ks, grid, device)
        for ci, c in enumerate(CONDS):
            for k in range(K):
                fill = dpix[d_index[don_ix[(ai, c, k)]]].to(device).float() / 255
                p = curves(xp, keep, fill, target)
                mif[i, :, ci, k], lif[i, :, ci, k] = p[:, 0], p[:, 1]
        p = curves(xp, keep, dpix[d_index[ex_ix[ai]]].to(device).float() / 255, target)
        ex_mif[i] = p[:, 0]
        if (i + 1) % 50 == 0 or i + 1 == nI:
            print(f"[{run}] {i + 1}/{nI} images ({time.time() - t0:.0f}s)", flush=True)

    mif_auc, lif_auc = auc(mif, x), auc(lif, x)
    rows = []
    for i in range(nI):
        ai = int(test.attr_idx[i])
        for mi, m in enumerate(METHODS):
            for ci, c in enumerate(CONDS):
                for k in range(K):
                    rows.append(dict(img_idx=ai, img_filename=test.img_filename[i], y=int(test.y[i]),
                                     place=int(test.place[i]), group=int(test.y[i] * 2 + test.place[i]),
                                     aligned=int(test.y[i] == test.place[i]), target=int(ameta.target[i]),
                                     method=m, cond=c, k=k, donor_filename=don_ix[(ai, c, k)],
                                     mif_auc=mif_auc[i, mi, ci, k], lif_auc=lif_auc[i, mi, ci, k],
                                     srg=lif_auc[i, mi, ci, k] - mif_auc[i, mi, ci, k],
                                     p_orig=mif[i, mi, ci, k, 0], p_full_donor=mif[i, mi, ci, k, -1]))
    df = pd.DataFrame(rows)
    df.insert(0, "run", run)
    df.to_csv(out / "auc.csv", index=False)
    np.savez_compressed(out / "curves.npz", mif=mif, lif=lif, x=x, methods=np.array(METHODS), conds=np.array(CONDS),
                        img_idx=test.attr_idx.values)

    # 재현 검사: 기존 1장 donor 로 다시 잰 MIF AUC vs outputs/faithfulness 의 trainset MIF AUC
    old = pd.read_csv(Path(args.ref_faith_root) / run / "auc.csv").query("baseline == 'trainset'")
    old = old.set_index(["img_filename", "method"]).mif_auc
    new_auc = auc(ex_mif, x)
    chk = pd.DataFrame([dict(img_filename=test.img_filename[i], method=m, mif_auc_new=new_auc[i, mi],
                             mif_auc_old=old[(test.img_filename[i], m)]) for i in range(nI) for mi, m in enumerate(METHODS)])
    chk["abs_diff"] = (chk.mif_auc_new - chk.mif_auc_old).abs()
    chk.to_csv(out / "existing1_check.csv", index=False)

    cfg = dict(run=run, n_images=nI, methods=METHODS, conds=CONDS, K=K, grid=grid, step_patches=args.step_patches,
               n_points=nP, score="softmax prob of target", target_source=str(adir / "meta.csv"),
               donor_seed=args.donor_seed, donors=str(Path(args.donor_dir) / "donors.csv"), amp_fp16=not args.no_amp,
               existing1_check_max_abs_diff=float(chk.abs_diff.max()), seconds=round(time.time() - t0, 1))
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    summ = df.groupby(["method", "cond"]).srg.mean().unstack().round(3)
    print(f"[{run}] done ({cfg['seconds']}s), existing1 재현 최대 차 {cfg['existing1_check_max_abs_diff']:.4f}\n"
          f"{summ.to_string()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", nargs="*", default=None, help="생략하면 기존 12개")
    ap.add_argument("--ckpt_root", default=str(REPO / "models"))
    ap.add_argument("--attr_root", default=str(REPO / "outputs" / "attributions"))
    ap.add_argument("--ref_faith_root", default=str(REPO / "outputs" / "faithfulness"), help="재현 검사용 기존 결과")
    ap.add_argument("--donor_dir", default=str(REPO / "outputs" / "donor_control"), help="donors.csv 위치")
    ap.add_argument("--out_root", default=str(REPO / "outputs" / "donor_control"))
    ap.add_argument("--split", default=str(REPO / "splits" / "test_xai800.csv"))
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--donor_seed", type=int, default=0)
    ap.add_argument("--make_donors_only", action="store_true", help="donor 목록·보고만 만들고 끝 (CPU)")
    ap.add_argument("--grid", type=int, default=14)
    ap.add_argument("--step_patches", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="그룹별 limit/4 장만 (동작 확인용, 결과 해석 금지)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    donor_dir = Path(args.donor_dir)
    if args.make_donors_only:
        make_donors(args.data_dir, args.split, args.K, args.donor_seed, donor_dir)
        return
    assert (donor_dir / "donors.csv").exists(), "먼저 --make_donors_only 로 donors.csv 를 만드세요"
    don = pd.read_csv(donor_dir / "donors.csv")
    ex = pd.read_csv(donor_dir / "donors_existing1.csv")
    assert don.k.max() + 1 == args.K and list(don.cond.unique()) == CONDS

    set_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = args.runs or RUNS12
    test = pd.read_csv(args.split)
    test["attr_idx"] = np.arange(len(test))
    assert (don.groupby("attr_idx").img_filename.first().values == test.img_filename.values).all()
    if args.limit:
        test = test.groupby(["y", "place"], group_keys=False).head(max(1, args.limit // 4)).reset_index(drop=True)
    print(f"device={device} runs={runs} n_images={len(test)} conds={CONDS} K={args.K}", flush=True)

    xs_pix = load_pix(test, "img_filename", args.data_dir, args.num_workers)
    use = pd.concat([don[don.attr_idx.isin(test.attr_idx)].donor_filename,
                     ex[ex.attr_idx.isin(test.attr_idx)].donor_filename]).drop_duplicates().reset_index(drop=True)
    dpix = load_pix(pd.DataFrame({"f": use}), "f", args.data_dir, args.num_workers)
    d_index = {f: j for j, f in enumerate(use)}
    print(f"loaded {len(xs_pix)} test images, {len(dpix)} unique donors (uint8)", flush=True)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    for run in runs:
        run_one(run, args, test, xs_pix, don, ex, dpix, d_index, device, mean, std)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
