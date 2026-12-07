"""분석 B: 기존 결과 재계산 (설계: docs/DONOR_CONTROL_DESIGN.md). CPU 전용, 새 forward 없음. 모델 24개.

입력
  outputs/faithfulness_m6/<run>/auc.csv     24개 run (resnet18/50 × ρ 0.5/0.75/0.95/0.99 × seed 0–2), 기법 6개, baseline 5종
  outputs/attributions/<run>/{meta.csv, <method>.npy}
  outputs/h3/prep/test_masks.npz            CUB segmentation 새 mask (800,224,224)
출력 (results/reanalysis/)
  validation_report.md
  b1_sd.csv, b1_ratio.csv                   B1 점수 SD 분해 (Random MIF / 기법 MIF / MRG) 와 ρ 0.5 대비 배율
  b2_pair_ci.csv                            B2 기법 쌍 차이 + paired bootstrap 95% 구간 + 동점 처리 부호
  b2_reversals.csv                          B2 run × metric × scope × 쌍: 기존 역전(점추정 부호 변화) vs 확정 역전
  b2_sensitivity.csv, b2_D.csv              B2 동점 처리 S, D (점추정)
  b3_lift.csv, b3_trend.csv                 B3 상위 20% patch 의 새 픽셀 비율, lift, 차이 / ρ 경향
  summary.md, figs/
  (outputs/reanalysis/b3_per_image.csv.gz   이미지별 원자료, git 제외)
사용: python src/reanalysis.py [--n_boot 2000]
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from faithfulness import patch_orders

REPO = Path(__file__).resolve().parent.parent
BASES = ["black", "mean", "blur", "inpaint", "trainset"]
METHODS6 = ["gradcam", "ig", "rise", "random", "smoothgrad", "lime"]
XAI3 = ["gradcam", "ig", "rise"]
XAI5 = ["gradcam", "ig", "rise", "smoothgrad", "lime"]
PAIRS5 = list(combinations(XAI5, 2))  # 기존 methods_ext 와 같은 순서
PAIRS3 = list(combinations(XAI3, 2))
GNAME = ["landbird_land", "landbird_water", "waterbird_land", "waterbird_water"]
SCOPES = {"all": [0, 1, 2, 3], "aligned": [0, 3], "conflicting": [1, 2], **{f"g{k}_{GNAME[k]}": [k] for k in range(4)}}
MAIN_SCOPES = ["all", "aligned", "conflicting"]
RHOS = ["050", "075", "095", "099"]
RUNS = [f"resnet{a}_rho{r}_seed{s}" for a in (18, 50) for r in RHOS for s in range(3)]
TOPK = 39  # 196 칸의 상위 20%


def parse_run(run):
    arch, rho, seed = run.split("_")
    return dict(arch=arch, rho=int(rho[3:]) / 100, seed=int(seed[-1]))


def group_mean(A, g):
    return np.stack([A[g == k].mean(0) for k in range(4)])


def scope_mean(GM, sc):
    return GM[SCOPES[sc]].mean(0)


def tau_S(sign):
    """sign: (..., n_pair, n_base) 기법 쌍 부호 (0 = 동점) -> S = 1 − 평균 τ-b (baseline 쌍), 유효 쌍 수"""
    taus = []
    for b1, b2 in combinations(range(sign.shape[-1]), 2):
        num = (sign[..., b1] * sign[..., b2]).sum(-1)
        den = np.sqrt((sign[..., b1] != 0).sum(-1) * (sign[..., b2] != 0).sum(-1))
        taus.append(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan))
    taus = np.stack(taus, -1)
    nv = (~np.isnan(taus)).sum(-1)
    with np.errstate(invalid="ignore"):
        S = 1 - np.where(nv > 0, np.nansum(taus, -1) / np.maximum(nv, 1), np.nan)
    return S, nv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--froot", default=str(REPO / "outputs" / "faithfulness_m6"))
    ap.add_argument("--aroot", default=str(REPO / "outputs" / "attributions"))
    ap.add_argument("--mask", default=str(REPO / "outputs" / "h3" / "prep" / "test_masks.npz"))
    ap.add_argument("--out", default=str(REPO / "results" / "reanalysis"))
    ap.add_argument("--raw_out", default=str(REPO / "outputs" / "reanalysis"))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out, raw = Path(args.out), Path(args.raw_out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    report = []
    ok = lambda c, msg: report.append(("PASS" if c else "FAIL", msg))

    # ---------------- 로딩
    test = pd.read_csv(REPO / "splits" / "test_xai800.csv")
    g = (test.y * 2 + test.place).values
    data = {}
    for r in RUNS:
        am = pd.read_csv(Path(args.aroot) / r / "meta.csv")
        ok((am.img_filename.values == test.img_filename.values).all(), f"[{r}] attribution meta 순서 = test_xai800")
        df = pd.read_csv(Path(args.froot) / r / "auc.csv")
        key = ["img_filename", "method", "baseline"]
        w = df.set_index(key).reindex(pd.MultiIndex.from_product([test.img_filename, METHODS6, BASES], names=key))
        ok(not w[["mif_auc", "lif_auc"]].isna().any().any() and not df.duplicated(key).any(),
           f"[{r}] auc.csv 800×6×5 완전, 중복 없음")
        data[r] = dict(mif=w.mif_auc.values.reshape(800, 6, 5), lif=w.lif_auc.values.reshape(800, 6, 5))
    M_ = {m: i for i, m in enumerate(METHODS6)}
    rng = np.random.default_rng(args.seed)  # 단계 7–9 와 같은 그룹별 복원추출 (같은 seed → 같은 추출)
    bidx = [p[rng.integers(0, len(p), size=(args.n_boot, len(p)))] for p in [np.where(g == k)[0] for k in range(4)]]
    boot_sc = lambda A, sc: np.stack([A[b].mean(1) for b in bidx], 1)[:, SCOPES[sc]].mean(1)

    # ---------------- B1 점수 SD 분해
    rows = []
    for r in RUNS:
        GM = group_mean(data[r]["mif"], g)  # (4, 6, 5)
        for sc in SCOPES:
            m = scope_mean(GM, sc)  # (6, 5)
            rnd = m[M_["random"]]
            for mt in METHODS6:
                rows.append(dict(run=r, **parse_run(r), scope=sc, method=mt, sd_random_mif=np.std(rnd),
                                 sd_mif=np.std(m[M_[mt]]), sd_mrg=np.std(rnd - m[M_[mt]])))
    b1 = pd.DataFrame(rows)
    b1.to_csv(out / "b1_sd.csv", index=False)
    for ref, meths in [(REPO / "results" / "analysis" / "score_variation.csv", ["gradcam", "ig", "rise", "random"]),
                       (REPO / "results" / "methods_ext" / "analysis" / "score_variation.csv", METHODS6)]:
        old = pd.read_csv(ref).query("metric == 'mif'")
        mm = old.merge(b1, on=["run", "scope", "method"])
        dmax = (mm.sd - mm.sd_mif).abs().max()
        ok(len(mm) == len(old) == 12 * len(SCOPES) * len(meths) and dmax < 1e-9,
           f"B1 (b) 기법별 MIF SD = {ref.relative_to(REPO)} ({len(mm)}행, 최대 차 {dmax:.1e})")
    rows = []
    for (arch, seed, sc, mt), d in b1.groupby(["arch", "seed", "scope", "method"]):
        d = d.set_index("rho")
        for rho in [0.75, 0.95, 0.99]:
            for qn in ["sd_random_mif", "sd_mif", "sd_mrg"]:
                rows.append(dict(arch=arch, seed=seed, scope=sc, method=mt, rho=rho, quantity=qn,
                                 sd_rho=d.loc[rho, qn], sd_rho050=d.loc[0.5, qn], ratio=d.loc[rho, qn] / d.loc[0.5, qn]))
    b1r = pd.DataFrame(rows)
    b1r.to_csv(out / "b1_ratio.csv", index=False)

    # ---------------- B2 동점 처리 순위 역전
    rows = []
    for r in RUNS:
        for q in ["mif", "srg"]:
            Q = -data[r]["mif"] if q == "mif" else data[r]["lif"] - data[r]["mif"]
            for a, a2 in PAIRS5:
                diff = Q[:, M_[a]] - Q[:, M_[a2]]
                for sc in MAIN_SCOPES:
                    pt = scope_mean(group_mean(diff, g), sc)
                    lo, hi = np.percentile(boot_sc(diff, sc), [2.5, 97.5], axis=0)
                    for bi, b in enumerate(BASES):
                        ex = bool(lo[bi] > 0 or hi[bi] < 0)
                        rows.append(dict(run=r, **parse_run(r), metric=q, scope=sc, pair=f"{a}-{a2}", baseline=b, d=pt[bi],
                                         ci_lo=lo[bi], ci_hi=hi[bi], ci_excludes_0=ex,
                                         sign_point=int(np.sign(pt[bi])), sign_tied=int(np.sign(pt[bi])) if ex else 0))
    pci = pd.DataFrame(rows)
    pci.to_csv(out / "b2_pair_ci.csv", index=False)
    for ref, pairs in [(REPO / "results" / "analysis" / "method_pair_differences.csv", PAIRS3),
                       (REPO / "results" / "methods_ext" / "analysis" / "method_pair_differences.csv", PAIRS5)]:
        old = pd.read_csv(ref)
        mm = old.merge(pci.query("scope == 'all'"), on=["run", "metric", "pair", "baseline"], suffixes=("_old", ""))
        dmax = max((mm.d_old - mm.d).abs().max(), (mm.ci_lo_old - mm.ci_lo).abs().max(), (mm.ci_hi_old - mm.ci_hi).abs().max())
        ok(len(mm) == len(old) and dmax < 1e-9, f"B2 쌍 차이·구간 = {ref.relative_to(REPO)} ({len(mm)}행, 최대 차 {dmax:.1e})")

    rows = []
    for (r, q, sc, pr), d in pci.groupby(["run", "metric", "scope", "pair"], sort=False):
        sp, st = d.sign_point.values, d.sign_tied.values
        rows.append(dict(run=r, **parse_run(r), metric=q, scope=sc, pair=pr, in_main3=tuple(pr.split("-")) in PAIRS3,
                         reversal_point=bool((sp > 0).any() and (sp < 0).any()),
                         reversal_confirmed=bool((st > 0).any() and (st < 0).any()), n_tied_baselines=int((st == 0).sum())))
    rev = pd.DataFrame(rows)
    old = pd.read_csv(REPO / "results" / "methods_ext" / "analysis" / "method_pair_differences.csv")
    old = old.groupby(["run", "metric", "pair"]).sign_changes_across_baselines.first().reset_index()
    mm = old.merge(rev.query("scope == 'all'"), on=["run", "metric", "pair"])
    ok(len(mm) == len(old) and (mm.sign_changes_across_baselines == mm.reversal_point).all(),
       f"B2 기존 역전(점추정 부호 변화) = methods_ext sign_changes_across_baselines ({len(mm)}행)")
    rev.to_csv(out / "b2_reversals.csv", index=False)

    rows = []
    for (r, q, sc), d in pci.groupby(["run", "metric", "scope"], sort=False):
        for ms, pairs in [(3, PAIRS3), (5, PAIRS5)]:
            names = [f"{a}-{b}" for a, b in pairs]
            dd = d.set_index(["pair", "baseline"])
            sp = np.array([[dd.loc[(p, b), "sign_point"] for b in BASES] for p in names])
            st = np.array([[dd.loc[(p, b), "sign_tied"] for b in BASES] for p in names])
            S0, nv0 = tau_S(sp)
            S1, nv1 = tau_S(st)
            rows.append(dict(run=r, **parse_run(r), metric=q, scope=sc, methods=ms, S_point=float(S0), S_tied=float(S1),
                             n_valid_base_pairs_tied=int(nv1), n_tied_signs=int((st == 0).sum()), n_signs=st.size))
    sens = pd.DataFrame(rows)
    # 검증: 동점 처리 없는 S = 기존 S (기존 12개: methods_ext sensitivity / 24개: rho_levels per_run)
    pr_old = pd.read_csv(REPO / "results" / "rho_levels" / "analysis" / "per_run.csv")
    pr_old = pr_old[pr_old.methods.isin(["3", "5"])].assign(methods=lambda x: x.methods.astype(int))
    mm = pr_old.merge(sens, on=["run", "metric", "scope", "methods"])
    dmax = (mm.S - mm.S_point).abs().max()
    ok(len(mm) == 24 * 2 * 3 * 2 and dmax < 1e-9, f"B2 동점 처리 없는 S = rho_levels per_run.csv S ({len(mm)}행, 최대 차 {dmax:.1e})")
    sens.to_csv(out / "b2_sensitivity.csv", index=False)
    rows = []
    for (arch, seed, q, sc, ms), d in sens.groupby(["arch", "seed", "metric", "scope", "methods"]):
        d = d.set_index("rho")
        for rho in [0.75, 0.95, 0.99]:
            rows.append(dict(arch=arch, seed=seed, metric=q, scope=sc, methods=ms, rho=rho,
                             D_point=d.loc[rho, "S_point"] - d.loc[0.5, "S_point"],
                             D_tied=d.loc[rho, "S_tied"] - d.loc[0.5, "S_tied"]))
    bD = pd.DataFrame(rows)
    bD.to_csv(out / "b2_D.csv", index=False)

    # ---------------- B3 새 영역 attribution 비율 (연속값)
    mk = np.load(args.mask, allow_pickle=True)
    ok((mk["img_filename"] == test.img_filename.values).all(), "B3 mask 파일명 순서 = test_xai800")
    bird = mk["bird"].astype(np.float32)
    pfrac = bird.reshape(800, 14, 16, 14, 16).mean((2, 4)).reshape(800, 196)  # patch 안 새 픽셀 비율
    chance = bird.reshape(800, -1).mean(1)
    ok(np.abs(pfrac.mean(1) - chance).max() < 1e-6, "B3 우연 수준 = patch 비율 평균 = 새 픽셀 비율")
    rows = []
    for r in RUNS:
        for mt in METHODS6:
            a = np.load(Path(args.aroot) / r / f"{mt}.npy", mmap_mode="r")
            top = np.empty((800, TOPK), np.int64)
            for s0 in range(0, 800, 100):
                t = torch.from_numpy(np.array(a[s0:s0 + 100], dtype=np.float32))[:, None]
                sc_ = F.adaptive_avg_pool2d(t, 14).flatten(1)
                top[s0:s0 + 100] = torch.argsort(sc_, dim=1, descending=True, stable=True)[:, :TOPK].numpy()
            for i in range(0, 800, 97):  # 몇 장은 faithfulness 의 patch_orders 와 직접 대조
                assert (patch_orders(a[i], 14)[0][:TOPK].numpy() == top[i]).all(), (r, mt, i)
            tf = np.take_along_axis(pfrac, top, 1).mean(1)
            rows.append(pd.DataFrame(dict(run=r, method=mt, img_idx=np.arange(800), group=g, top_frac=tf, chance=chance)))
        print(f"[B3] {r} done", flush=True)
    ok(True, "B3 상위 39칸 = faithfulness patch_orders 의 상위 39칸 (이미지 일부 직접 대조, assert)")
    per = pd.concat(rows)
    per.to_csv(raw / "b3_per_image.csv.gz", index=False)
    rows = []
    for (r, mt), d in per.groupby(["run", "method"], sort=False):
        for sc, gs in SCOPES.items():
            x = d[d.group.isin(gs)]
            rows.append(dict(run=r, **parse_run(r), method=mt, scope=sc, n=len(x), mean_top_frac=x.top_frac.mean(),
                             mean_chance=x.chance.mean(), lift=x.top_frac.mean() / x.chance.mean(),
                             diff=(x.top_frac - x.chance).mean()))
    b3 = pd.DataFrame(rows)
    b3m = b3.groupby(["arch", "rho", "method", "scope"])[["mean_top_frac", "mean_chance", "lift", "diff"]].mean().reset_index()
    pd.concat([b3, b3m.assign(seed="mean", run="mean")]).to_csv(out / "b3_lift.csv", index=False)
    rl = b3.query("method == 'random' and scope == 'all'").lift
    report.append(("INFO", f"B3 Random lift 범위 [{rl.min():.3f}, {rl.max():.3f}] (≈1 이어야 함)"))
    rows = []
    for (arch, mt, sc), d in b3.query("scope in @MAIN_SCOPES").groupby(["arch", "method", "scope"]):
        for seed, ds in d.groupby("seed"):
            ds = ds.set_index("rho")
            rows.append(dict(arch=arch, method=mt, scope=sc, seed=seed,
                             lift_rho050=ds.loc[0.5, "lift"], lift_rho095=ds.loc[0.95, "lift"],
                             shortcut_lower=bool(ds.loc[0.95, "lift"] < ds.loc[0.5, "lift"]),
                             spearman_rho_lift=spearmanr(ds.index, ds.lift)[0]))
    b3t = pd.DataFrame(rows)
    b3t.to_csv(out / "b3_trend.csv", index=False)

    fails = [m for s, m in report if s == "FAIL"]
    (out / "validation_report.md").write_text("# 분석 B 입력·재현 검증\n\n" + "\n".join(f"- {s}: {m}" for s, m in report) +
                                              f"\n\n**결과: {'모두 통과' if not fails else f'실패 {len(fails)}건'}**\n")
    print(f"[validation] checks={len(report)} fail={len(fails)}")
    if fails:
        print("\n".join(fails))
        raise SystemExit("검증 실패 — validation_report.md 확인")
    write_summary(out, b1r, rev, sens, bD, b3m, b3t)
    make_figs(out / "figs", b1r, b3m)


def write_summary(out, b1r, rev, sens, bD, b3m, b3t):
    pd.set_option("display.width", 200)
    blk = lambda df: "```\n" + df.to_string() + "\n```\n"
    L = ["# 분석 B 요약 (자동 생성, 설계: docs/DONOR_CONTROL_DESIGN.md)\n"]
    L.append("## B1. 점수 SD 배율 (ρ 0.95 / ρ 0.5 = shortcut/clean), scope = all, seed 값\n")
    t = b1r.query("rho == 0.95 and scope == 'all' and method in @XAI5")
    t = t.assign(v=t.ratio.round(2)).pivot_table(index=["quantity", "method"], columns=["arch", "seed"], values="v")
    L.append(blk(t))
    L.append("## B1. ρ 수준별 배율 (seed 평균), scope = all\n")
    t = b1r.query("scope == 'all' and method in @XAI5").groupby(["quantity", "method", "arch", "rho"]).ratio.mean().unstack(["arch", "rho"])
    L.append(blk(t.round(2)))
    L.append("## B2. 역전 수: 기존(점추정 부호 변화) vs 확정(동점 처리), 기법 3개 쌍 3개 × run\n")
    d = rev[rev.in_main3].groupby(["metric", "scope", "arch", "rho"])[["reversal_point", "reversal_confirmed"]].sum()
    L.append(blk(d.unstack(["arch"])))
    L.append("Grad-CAM–RISE 쌍만 (run 수 / 3 seed):\n")
    d = rev[rev.pair == "gradcam-rise"].groupby(["metric", "scope", "arch", "rho"])[["reversal_point", "reversal_confirmed"]].sum()
    L.append(blk(d.unstack(["arch"])))
    L.append("## B2. 동점 처리 S 와 D = S_ρ − S_0.5 (기법 3개, 점추정, seed 값)\n")
    t = bD.query("methods == 3 and rho == 0.95").assign(
        v=lambda x: x.D_point.round(2).astype(str) + " → " + x.D_tied.round(2).astype(str))
    L.append(blk(t.pivot_table(index=["metric", "scope"], columns=["arch", "seed"], values="v", aggfunc="first")))
    t = sens.query("methods == 3").groupby(["metric", "scope", "arch", "rho"])[["S_point", "S_tied", "n_tied_signs"]].mean()
    L.append("S seed 평균 (n_tied_signs = 15 개 부호 중 동점):\n")
    L.append(blk(t.round(3)))
    L.append("## B3. 상위 20% patch 의 새 픽셀 비율 lift (seed 평균), scope = all\n")
    t = b3m.query("scope == 'all'").pivot_table(index=["method"], columns=["arch", "rho"], values="lift")
    L.append(blk(t.round(2)))
    L.append("차이 (상위 비율 − 우연 수준):\n")
    t = b3m.query("scope == 'all'").pivot_table(index=["method"], columns=["arch", "rho"], values="diff")
    L.append(blk(t.round(3)))
    L.append("그룹별 lift (seed 평균):\n")
    t = b3m.query("scope not in ['all']").pivot_table(index=["arch", "rho", "scope"], columns="method", values="lift")
    L.append(blk(t.round(2)))
    L.append("shortcut(ρ 0.95) lift < clean 인 seed 수 / Spearman(ρ, lift) 양수 seed 수 (scope = all):\n")
    t = b3t.query("scope == 'all'").groupby(["arch", "method"]).agg(
        shortcut_lower=("shortcut_lower", "sum"), spearman_pos=("spearman_rho_lift", lambda v: int((v > 0).sum())),
        spearman_mean=("spearman_rho_lift", "mean"))
    L.append(blk(t.round(2)))
    (out / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


def make_figs(fdir, b1r, b3m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                         "axes.edgecolor": "#e4e3df", "font.size": 9, "legend.frameon": False})
    MC = {"gradcam": "#2a78d6", "ig": "#8a8984", "rise": "#eb6834", "random": "#1baf7a", "smoothgrad": "#9b59b6", "lime": "#c0392b"}
    AN = {"resnet18": "ResNet-18", "resnet50": "ResNet-50"}
    QN = {"sd_random_mif": "(a) Random MIF", "sd_mif": "(b) method MIF", "sd_mrg": "(c) MRG"}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True)
    for i, arch in enumerate(["resnet18", "resnet50"]):
        for j, qn in enumerate(QN):
            ax = axes[i, j]
            d = b1r.query("arch == @arch and quantity == @qn and scope == 'all'")
            for mt in XAI5 if qn != "sd_random_mif" else ["random"]:
                dm = d[d.method == mt].groupby("rho").ratio.mean()
                ax.plot([0.5] + list(dm.index), [1] + list(dm.values), "o-", color=MC[mt], label=mt, ms=4)
            ax.axhline(1, color="#52514e", lw=1)
            ax.set_yscale("log")
            ax.set_title(f"{AN[arch]} · {QN[qn]}")
            if i == 1:
                ax.set_xlabel("ρ")
            if j == 0:
                ax.set_ylabel("SD over 5 baselines / SD at ρ 0.5")
    axes[0, 1].legend(ncol=3, fontsize=7.5)
    fig.suptitle("B1: score SD across baselines, ratio to ρ 0.5 (seed mean, all 800 images)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fdir / "fig_b1_sd_ratio.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, arch in zip(axes, ["resnet18", "resnet50"]):
        d = b3m.query("arch == @arch and scope == 'all'")
        for mt in METHODS6:
            dm = d[d.method == mt].set_index("rho").lift
            ax.plot(dm.index, dm.values, "o-", color=MC[mt], label=mt, ms=4)
        ax.axhline(1, color="#52514e", lw=1)
        ax.set_title(AN[arch])
        ax.set_xlabel("ρ")
    axes[0].set_ylabel("lift = bird share in top-20% patches / bird share in image")
    axes[0].legend(ncol=3, fontsize=7.5)
    fig.suptitle("B3: bird-region attribution lift (seed mean, all 800 images)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fdir / "fig_b3_lift.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
