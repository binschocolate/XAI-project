"""실험 A 분석: Train-set donor 통제 (설계: docs/DONOR_CONTROL_DESIGN.md). CPU 전용.

입력
  outputs/donor_control/<run>/{auc.csv, config.json}         (src/donor_control.py)
  outputs/donor_control/{donors_report.csv, donor_train_overlap.csv, donors_existing1.csv}
  outputs/faithfulness/<run>/auc.csv                          기존 baseline 5종 (black/mean/blur/inpaint/trainset=기존 1장)
출력 (results/donor_control/)
  validation_report.md   입력 검사
  cond_scores.csv        (1) run × scope × method × source 평균 MIF/LIF/SRG (+ donor 4장 사이 SD)
  bg_effect.csv          (2) run 별 Δ = MIF(같은 배경) − MIF(반대 배경) [+ 구간], Δ_cls (배경 같음/반대)
  bg_paired.csv          (2) Δ_shortcut − Δ_clean (arch·seed, arch 평균 + bootstrap 95% 구간)
  pair_signs.csv         (3)(4) 기법 쌍 차이 + 구간 + 동점 처리 부호 (source 별)
  reversal_runs.csv      (3) run × scope × metric × source: 확정 역전 여부, 변별력(SRG 차이), 기준 없음 쌍 수
  noise_k4.csv           (4) random_K4 vs 기존 1장 순위 비교
  posthoc_existing1.csv  보조: 기존 1장 donor 의 사후 (배경, class) 조건 분해 (탐색, 판정 안 함)
  donors_report.csv, donor_train_overlap.csv   donor 추출 보고 (복사)
  summary.md             사전 기준에 따른 판정 (자동)
  figs/fig_srg_by_donor.png, figs/fig_bg_delta.png
사용: python src/donor_analysis.py [--froot outputs/donor_control_smoke --out outputs/donor_analysis_smoke --n_runs 1]
"""
import argparse
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
METHODS = ["gradcam", "ig", "rise", "random"]
XAI = ["gradcam", "ig", "rise"]
PAIRS = list(combinations(XAI, 2))
CONDS = ["bg_same-cls_same", "bg_same-cls_diff", "bg_opp-cls_same", "bg_opp-cls_diff", "random_K4"]
REF_BASES = ["black", "mean", "blur", "inpaint"]
SOURCES = REF_BASES + ["trainset"] + CONDS  # trainset = 기존 1장 donor
SCOPES = {"all": [0, 1, 2, 3], "aligned": [0, 3], "conflicting": [1, 2]}
MAIN_SCOPES = ["all", "aligned", "conflicting"]


def parse_run(run):
    arch, rho, seed = run.split("_")
    return arch, ("shortcut" if rho == "rho095" else "clean"), int(seed[-1])


def group_mean(A, g):
    return np.stack([A[g == k].mean(0) if (g == k).any() else np.full(A.shape[1:], np.nan) for k in range(4)])


def scope_mean(GM, sc):
    return np.nanmean(GM[SCOPES[sc]], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--froot", default=str(REPO / "outputs" / "donor_control"))
    ap.add_argument("--donor_dir", default=str(REPO / "outputs" / "donor_control"))
    ap.add_argument("--base_root", default=str(REPO / "outputs" / "faithfulness"))
    ap.add_argument("--out", default=str(REPO / "results" / "donor_control"))
    ap.add_argument("--n_runs", type=int, default=12)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    froot, out = Path(args.froot), Path(args.out)
    (out / "figs").mkdir(parents=True, exist_ok=True)
    report = []
    ok = lambda c, msg: report.append(("PASS" if c else "FAIL", msg))

    # ---------------- 로딩 + 검사
    runs = sorted(p.parent.name for p in froot.glob("*/auc.csv"))
    ok(len(runs) == args.n_runs, f"run 수 = {len(runs)} (기대 {args.n_runs})")
    don = pd.read_csv(Path(args.donor_dir) / "donors.csv")
    am_cache = {}
    data, files = {}, []
    for r in runs:
        df = pd.read_csv(froot / r / "auc.csv")
        cfg = json.loads((froot / r / "config.json").read_text())
        K = cfg["K"]
        imgs = np.sort(df.img_idx.unique())
        n = len(imgs)
        files.append(tuple(imgs))
        key = ["img_idx", "method", "cond", "k"]
        ok(not df.duplicated(key).any(), f"[{r}] (img, method, cond, k) 중복 없음")
        ok(len(df) == n * len(METHODS) * len(CONDS) * K, f"[{r}] 행 수 {len(df)} = {n}×{len(METHODS)}×{len(CONDS)}×{K}")
        idx = pd.MultiIndex.from_product([imgs, METHODS, CONDS, range(K)], names=key)
        w = df.set_index(key).reindex(idx)
        ok(not w[["mif_auc", "lif_auc"]].isna().any().any(), f"[{r}] 누락 없음")
        mrg = w.reset_index().merge(don, left_on=["img_idx", "cond", "k"], right_on=["attr_idx", "cond", "k"], how="left")
        ok((mrg.donor_filename_x == mrg.donor_filename_y).all(), f"[{r}] donor = donors.csv")
        mif = w.mif_auc.values.reshape(n, len(METHODS), len(CONDS), K)
        lif = w.lif_auc.values.reshape(n, len(METHODS), len(CONDS), K)
        for name, a, lo in [("MIF", mif, 0), ("LIF", lif, 0)]:
            ok(np.isfinite(a).all() and a.min() >= lo - 1e-6 and a.max() <= 1 + 1e-6, f"[{r}] {name} 범위 [{a.min():.3f}, {a.max():.3f}]")
        # 곡선 시작점 = 원본 예측 확률
        am = pd.read_csv(REPO / "outputs" / "attributions" / r / "meta.csv")
        p_t = np.where(am.target == 1, am.p_wb, 1 - am.p_wb)[imgs]
        d0 = np.abs(w.p_orig.values.reshape(n, -1) - p_t[:, None]).max()
        ok(d0 < 0.02, f"[{r}] 곡선 시작점 vs 원본 예측 확률 최대 차 {d0:.4f} (허용 0.02)")
        ok((w.target.values.reshape(n, -1) == am.target.values[imgs][:, None]).all() and (am.target == am.pred).all(),
           f"[{r}] target = 원본 예측 class")
        ok(cfg["existing1_check_max_abs_diff"] < 0.02,
           f"[{r}] 기존 1장 donor 재현: 기존 trainset MIF AUC 와 최대 차 {cfg['existing1_check_max_abs_diff']:.4f} (허용 0.02)")
        # 기존 baseline 5종
        b = pd.read_csv(Path(args.base_root) / r / "auc.csv")
        b = b[b.img_idx.isin(imgs)].set_index(["img_idx", "method", "baseline"]).reindex(
            pd.MultiIndex.from_product([imgs, METHODS, REF_BASES + ["trainset"]]))
        ok(not b[["mif_auc", "lif_auc"]].isna().any().any(), f"[{r}] 기존 baseline 결과 대응")
        bm = b.mif_auc.values.reshape(n, len(METHODS), 5)
        bl = b.lif_auc.values.reshape(n, len(METHODS), 5)
        g = df.drop_duplicates("img_idx").set_index("img_idx").group.reindex(imgs).values
        data[r] = dict(mif=np.concatenate([bm, mif.mean(-1)], -1), lif=np.concatenate([bl, lif.mean(-1)], -1),
                       mif_k=mif, g=g, imgs=imgs, K=K)
    ok(len(set(files)) == 1, f"{len(runs)}개 run 의 이미지 목록 동일")
    fails = [m for s, m in report if s == "FAIL"]
    (out / "validation_report.md").write_text("# 실험 A 입력 검증\n\n" + "\n".join(f"- {s}: {m}" for s, m in report) +
                                              f"\n\n**결과: {'모두 통과' if not fails else f'실패 {len(fails)}건'}**\n")
    print(f"[validation] checks={len(report)} fail={len(fails)}")
    if fails:
        raise SystemExit("검증 실패 — validation_report.md 확인")
    for f in ["donors_report.csv", "donor_train_overlap.csv"]:
        shutil.copy(Path(args.donor_dir) / f, out / f)

    meta = {r: dict(zip(["arch", "model", "seed"], parse_run(r))) for r in runs}
    S_ = {s: i for i, s in enumerate(SOURCES)}
    M_ = {m: i for i, m in enumerate(METHODS)}
    g0 = data[runs[0]]["g"]
    rng = np.random.default_rng(args.seed)  # 단계 7–9 와 같은 그룹별 복원추출
    pos = [np.where(g0 == k)[0] for k in range(4)]
    bidx = [p[rng.integers(0, len(p), size=(args.n_boot, len(p)))] for p in pos]
    boot_GM = lambda A: np.stack([A[b].mean(1) for b in bidx], 1)  # (R,4,...)
    boot_sc = lambda A, sc: boot_GM(A)[:, SCOPES[sc]].mean(1)
    ci = lambda v: np.nanpercentile(v, [2.5, 97.5], axis=0)

    # ---------------- (1) source 별 점수
    rows = []
    for r in runs:
        d = data[r]
        GMm, GMl = group_mean(d["mif"], d["g"]), group_mean(d["lif"], d["g"])
        sd_k = group_mean(d["mif_k"].std(-1, ddof=1), d["g"])  # donor 4장 사이 SD (이미지별) 의 평균
        for sc in MAIN_SCOPES:
            m_, l_, s_ = scope_mean(GMm, sc), scope_mean(GMl, sc), scope_mean(sd_k, sc)
            for mi, m in enumerate(METHODS):
                for si, s in enumerate(SOURCES):
                    rows.append(dict(run=r, **meta[r], scope=sc, method=m, source=s, mif=m_[mi, si], lif=l_[mi, si],
                                     srg=l_[mi, si] - m_[mi, si],
                                     donor_sd_mif=s_[mi, si - 5] if si >= 5 else np.nan))
    cs = pd.DataFrame(rows)
    cs.to_csv(out / "cond_scores.csv", index=False)

    # ---------------- (2) 배경 효과 Δ, Δ_cls
    def deltas(mif):
        """mif: (n, M, sources) -> dict of (n, M)"""
        c = lambda s: mif[..., S_[s]]
        same = (c("bg_same-cls_same") + c("bg_same-cls_diff")) / 2
        opp = (c("bg_opp-cls_same") + c("bg_opp-cls_diff")) / 2
        return dict(delta_bg=same - opp, delta_cls_bgsame=c("bg_same-cls_same") - c("bg_same-cls_diff"),
                    delta_cls_bgopp=c("bg_opp-cls_same") - c("bg_opp-cls_diff"))
    DL = {r: deltas(data[r]["mif"]) for r in runs}
    rows, DB = [], {}
    for r in runs:
        DB[r] = {}
        for sc in MAIN_SCOPES:
            row = {}
            for qn, A in DL[r].items():
                pt = scope_mean(group_mean(A, data[r]["g"]), sc)
                bt = boot_sc(A, sc)  # (R, M)
                if qn == "delta_bg":
                    DB[r][sc] = bt
                lo, hi = ci(bt)
                row[qn] = (pt, lo, hi)
            for mi, m in enumerate(METHODS):
                rows.append(dict(run=r, **meta[r], scope=sc, method=m,
                                 **{f"{qn}{suf}": v[j][mi] for qn, v in row.items() for j, suf in enumerate(["", "_lo", "_hi"])}))
    be = pd.DataFrame(rows)
    be.to_csv(out / "bg_effect.csv", index=False)

    archs = sorted({meta[r]["arch"] for r in runs})
    run_of = {(meta[r]["arch"], meta[r]["model"], meta[r]["seed"]): r for r in runs}
    seeds = sorted({meta[r]["seed"] for r in runs})
    rows = []
    for arch in archs:
        for sc in MAIN_SCOPES:
            for mi, m in enumerate(METHODS):
                diffs, bts = [], []
                for s in seeds:
                    rs, rc = run_of.get((arch, "shortcut", s)), run_of.get((arch, "clean", s))
                    if rs is None or rc is None:
                        continue
                    get = lambda rr, sc=sc, m=m: be[(be.run == rr) & (be.scope == sc) & (be.method == m)].iloc[0]
                    dS, dC = get(rs).delta_bg, get(rc).delta_bg
                    bt = DB[rs][sc][:, mi] - DB[rc][sc][:, mi]
                    lo, hi = ci(bt)
                    diffs.append(dS - dC)
                    bts.append(bt)
                    rows.append(dict(arch=arch, seed=s, scope=sc, method=m, delta_clean=dC, delta_shortcut=dS,
                                     diff=dS - dC, ci_lo=lo, ci_hi=hi))
                if diffs:
                    lo, hi = ci(np.mean(bts, 0))
                    rows.append(dict(arch=arch, seed="mean", scope=sc, method=m, diff=float(np.mean(diffs)), ci_lo=lo,
                                     ci_hi=hi, n_seeds_pos=int(np.sum(np.array(diffs) > 0)), n_seeds=len(diffs)))
    bp = pd.DataFrame(rows)
    bp.to_csv(out / "bg_paired.csv", index=False)

    # ---------------- (3)(4) 기법 쌍 부호 (동점 처리)
    rows = []
    for r in runs:
        d = data[r]
        for q in ["srg", "mif"]:
            Q = -d["mif"] if q == "mif" else d["lif"] - d["mif"]  # 클수록 좋음
            for a, a2 in PAIRS:
                diff = Q[:, M_[a]] - Q[:, M_[a2]]  # (n, sources)
                for sc in MAIN_SCOPES:
                    pt = scope_mean(group_mean(diff, d["g"]), sc)
                    lo, hi = ci(boot_sc(diff, sc))
                    for si, s in enumerate(SOURCES):
                        excl = bool(lo[si] > 0 or hi[si] < 0)
                        rows.append(dict(run=r, **meta[r], metric=q, scope=sc, pair=f"{a}-{a2}", source=s, d=pt[si],
                                         ci_lo=lo[si], ci_hi=hi[si], sign=int(np.sign(pt[si])) if excl else 0))
    ps = pd.DataFrame(rows)
    ps.to_csv(out / "pair_signs.csv", index=False)

    # 변별력: 3기법 평균 SRG 의 최대 − 최소
    spread = cs[cs.method.isin(XAI)].groupby(["run", "scope", "source"]).srg.agg(lambda v: v.max() - v.min()).rename("srg_spread")
    rows = []
    for (r, q, sc), grp in ps.groupby(["run", "metric", "scope"]):
        sg = grp.pivot(index="pair", columns="source", values="sign")
        refsum_p = (sg[REF_BASES] > 0).sum(1)
        refsum_n = (sg[REF_BASES] < 0).sum(1)
        ref = pd.Series(np.where(refsum_p >= 3, 1, np.where(refsum_n >= 3, -1, 0)), index=sg.index)  # 0 = 기준 없음
        ref_spread = np.mean([spread[(r, sc, b)] for b in REF_BASES])
        for s in ["trainset"] + CONDS:
            rev = (ref != 0) & (sg[s] == -ref)
            sp = spread[(r, sc, s)]
            rows.append(dict(run=r, **meta[r], metric=q, scope=sc, source=s, reversal=bool(rev.any()),
                             reversed_pairs=";".join(rev.index[rev]), gradcam_rise_reversal=bool(rev.get("gradcam-rise", False)),
                             n_pairs_no_reference=int((ref == 0).sum()), srg_spread=sp, ref_srg_spread=ref_spread,
                             low_discrimination=bool(sp < 0.5 * ref_spread),
                             reference=";".join(f"{p}:{int(v):+d}" for p, v in ref.items())))
    rr = pd.DataFrame(rows)
    rr.to_csv(out / "reversal_runs.csv", index=False)

    def judge_reversal(q):
        d = rr.query("metric==@q and scope=='all'")
        ss = d[d.source == "bg_same-cls_same"].set_index("run")
        judgeable = ss.index[~ss.low_discrimination]
        cnt, den = {}, {}
        for s in CONDS:
            x = d[(d.source == s) & d.run.isin(judgeable) & ~d.low_discrimination]
            cnt[s], den[s] = int(x.reversal.sum()), len(x)
        if len(judgeable) < 6:
            verdict = "판정 불가 (같은 배경·같은 class 조건이 변별력 부족인 run 이 많음)"
        elif cnt["bg_same-cls_same"] <= cnt["bg_opp-cls_same"] - 2 and cnt["bg_same-cls_same"] <= cnt["bg_opp-cls_diff"] - 2:
            verdict = "같은 배경·같은 class donor 에서 역전 감소"
        else:
            verdict = "donor 조건에 따른 역전 차이 없음"
        n_low = {s: int(d[(d.source == s)].low_discrimination.sum()) for s in ["trainset"] + CONDS}
        return verdict, len(judgeable), cnt, den, n_low

    # (4) random_K4 vs 기존 1장
    rows = []
    for (r, q, sc), grp in ps.groupby(["run", "metric", "scope"]):
        sg = grp.pivot(index="pair", columns="source", values="sign")
        dif = (sg["random_K4"] != 0) & (sg["trainset"] != 0) & (sg["random_K4"] == -sg["trainset"])
        rows.append(dict(run=r, **meta[r], metric=q, scope=sc, rank_differs=bool(dif.any()),
                         differing_pairs=";".join(dif.index[dif]),
                         signs_trainset=";".join(f"{p}:{int(v):+d}" for p, v in sg["trainset"].items()),
                         signs_random_K4=";".join(f"{p}:{int(v):+d}" for p, v in sg["random_K4"].items())))
    nk = pd.DataFrame(rows)
    nk.to_csv(out / "noise_k4.csv", index=False)

    # ---------------- 보조: 기존 1장 donor 의 사후 조건 분해 (탐색)
    ex = pd.read_csv(Path(args.donor_dir) / "donors_existing1.csv").set_index("attr_idx")
    rows = []
    for r in runs:
        d = data[r]
        pc = ex.posthoc_cond.reindex(d["imgs"]).values
        for sc in MAIN_SCOPES:
            sel = np.isin(d["g"], SCOPES[sc])
            for mi, m in enumerate(METHODS):
                v = d["mif"][:, mi, S_["trainset"]]
                mm = {c: (v[sel & (pc == c)].mean() if (sel & (pc == c)).any() else np.nan) for c in CONDS[:4]}
                nn = {f"n_{c}": int((sel & (pc == c)).sum()) for c in CONDS[:4]}
                rows.append(dict(run=r, **meta[r], scope=sc, method=m, **{f"mif_{c}": x for c, x in mm.items()}, **nn,
                                 delta_bg=(mm["bg_same-cls_same"] + mm["bg_same-cls_diff"]) / 2 -
                                 (mm["bg_opp-cls_same"] + mm["bg_opp-cls_diff"]) / 2))
    ph = pd.DataFrame(rows)
    ph.to_csv(out / "posthoc_existing1.csv", index=False)

    # ---------------- 판정 (summary.md)
    L = ["# 실험 A 요약 (자동 생성, 사전 기준: docs/DONOR_CONTROL_DESIGN.md)\n"]
    if bp.empty:  # smoke: clean–shortcut 쌍이 없음
        L.append("(clean–shortcut 쌍이 없어 (2) 판정 생략 — smoke)\n")
        archs_j = []
    else:
        archs_j = archs
    main = bp.query("method=='random' and scope=='all'") if not bp.empty else bp
    full = {}
    L.append("## (2) 배경 효과 — 주 판정: Random 순서 MIF 의 Δ_shortcut − Δ_clean (scope = all)\n")
    L.append("| arch | seed 별 diff | 양수 seed | arch 평균 [95%] |\n|---|---|---|---|")
    for arch in archs_j:
        sd = main[(main.arch == arch) & (main.seed != "mean")]
        mn = main[(main.arch == arch) & (main.seed == "mean")].iloc[0]
        full[arch] = (mn.n_seeds_pos == mn.n_seeds == 3) and mn.ci_lo > 0
        L.append(f"| {arch} | {', '.join(f'{v:+.4f}' for v in sd['diff'])} | {mn.n_seeds_pos}/{mn.n_seeds} | "
                 f"{mn['diff']:+.4f} [{mn.ci_lo:+.4f}, {mn.ci_hi:+.4f}] |")
    npos = {a: int(main[(main.arch == a) & (main.seed == "mean")].n_seeds_pos.iloc[0]) for a in archs_j}
    if not archs_j:
        v2 = "판정 생략 (smoke)"
    elif all(full.values()):
        v2 = "지지"
    elif any(full.values()) or all(n >= 2 for n in npos.values()):
        v2 = "부분 지지"
    else:
        v2 = "미지지"
    L.append(f"\n**판정: {v2}** (지지 = 두 arch 모두 seed 3/3 양수 + arch 평균 구간 하한 > 0; "
             f"부분 = 한 arch 만 충족 또는 두 arch 모두 seed 2/3 이상 양수)\n")
    L.append("보조 — Δ (clean / shortcut, seed 평균), Random 순서 MIF:\n")
    t = be.query("method=='random'").groupby(["arch", "model", "scope"])[["delta_bg", "delta_cls_bgsame", "delta_cls_bgopp"]].mean()
    L.append("```\n" + t.round(4).to_string() + "\n```\n")
    for q, lab in [("srg", "주"), ("mif", "보조")]:
        v, nj, cnt, den, nlow = judge_reversal(q)
        L.append(f"## (3) 역전 — {q.upper()} ({lab}), scope = all\n")
        L.append(f"- 판정 가능 run (같은 배경·같은 class 가 변별력 충분): {nj}/{len(runs)}")
        L.append("- 확정 역전이 있는 run 수 / 센 run 수: " + ", ".join(f"{s} {cnt[s]}/{den[s]}" for s in CONDS))
        L.append("- 변별력 부족 run 수: " + ", ".join(f"{s} {nlow[s]}" for s in nlow))
        n_ex = int(rr[(rr.metric == q) & (rr.scope == "all") & (rr.source == "trainset")].reversal.sum())
        L.append(f"- 참고: 기존 1장(trainset) 확정 역전 run {n_ex}/{len(runs)}")
        L.append(f"\n**판정 ({lab}): {v}**\n")
    L.append("## (4) donor 1장 잡음: random_K4 vs 기존 1장 (scope = all)\n")
    for q in ["srg", "mif"]:
        k = int(nk.query("metric==@q and scope=='all'").rank_differs.sum())
        L.append(f"- {q.upper()}: 순위가 다른 run {k}/{len(runs)} → "
                 f"{'donor 1장 잡음이 순위를 바꿀 만큼 크다' if k >= 3 else '1장 결과의 순위는 K=4 평균과 일치'}")
    L.append("\n## 보조 (탐색, 판정 안 함): 기존 1장 donor 사후 분해 — Random MIF Δ_bg (seed 평균)\n")
    L.append("```\n" + ph.query("method=='random'").groupby(["arch", "model", "scope"]).delta_bg.mean().round(4).to_string() + "\n```")
    ov = pd.read_csv(out / "donor_train_overlap.csv")
    ov["model"] = ov.run.map(lambda r: parse_run(r)[1])
    L.append("\n## donor 중 학습 split 비율 (model 평균)\n")
    L.append("```\n" + ov.groupby(["model", "cond"]).frac_in_train_split.mean().unstack().round(3).to_string() + "\n```")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    make_figs(out / "figs", cs, bp, archs, bool(archs_j))


def make_figs(fdir, cs, bp, archs, paired=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                         "axes.edgecolor": "#e4e3df", "font.size": 9, "legend.frameon": False})
    MC = {"gradcam": "#2a78d6", "ig": "#8a8984", "rise": "#eb6834", "random": "#1baf7a"}
    AN = {"resnet18": "ResNet-18", "resnet50": "ResNet-50"}
    xs = ["trainset"] + CONDS
    xl = ["existing\n1 donor", "bg same\ncls same", "bg same\ncls diff", "bg opp\ncls same", "bg opp\ncls diff", "random\nK4"]
    fig, axes = plt.subplots(len(archs), 2, figsize=(11, 3.6 * len(archs)), sharey=True, squeeze=False)
    for i, arch in enumerate(archs):
        for j, model in enumerate(["clean", "shortcut"]):
            ax = axes[i, j]
            d = cs.query("arch==@arch and model==@model and scope=='all'")
            for m in METHODS:
                dm = d[d.method == m]
                mean = dm.groupby("source").srg.mean().reindex(xs)
                ax.plot(range(len(xs)), mean.values, color=MC[m], lw=2, label=m)
                for _, row in dm[dm.source.isin(xs)].iterrows():
                    ax.scatter(xs.index(row.source) + (METHODS.index(m) - 1.5) * 0.06, row.srg, color=MC[m], s=10, alpha=0.6)
            ax.set_xticks(range(len(xs)), xl, fontsize=7.5)
            ax.set_title(f"{AN[arch]} · {model}")
            if j == 0:
                ax.set_ylabel("SRG (LIF − MIF), 800 images")
    axes[0, 0].legend(ncol=4, fontsize=8)
    fig.suptitle("Experiment A: SRG by train-set donor condition (line = seed mean, dots = seeds)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(fdir / "fig_srg_by_donor.png", dpi=140)
    plt.close(fig)

    if not paired:
        return
    d = bp.query("method=='random' and scope=='all'")
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for i, arch in enumerate(archs):
        ds = d[(d.arch == arch) & (d.seed != "mean")]
        dm = d[(d.arch == arch) & (d.seed == "mean")].iloc[0]
        ax.scatter([i] * len(ds), ds["diff"], color="#8a8984", s=25, zorder=2)
        ax.errorbar(i + 0.15, dm["diff"], yerr=[[dm["diff"] - dm.ci_lo], [dm.ci_hi - dm["diff"]]], fmt="o", color="#2a78d6", capsize=4)
    ax.axhline(0, color="#52514e", lw=1)
    ax.set_xticks(range(len(archs)), [AN[a] for a in archs])
    ax.set_xlim(-0.5, len(archs) - 0.5)
    ax.set_ylabel("Δ_shortcut − Δ_clean (Random MIF)")
    ax.set_title("Background effect of donor (grey = seeds, blue = mean [95%])", fontsize=9)
    fig.tight_layout()
    fig.savefig(fdir / "fig_bg_delta.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
