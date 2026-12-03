"""Thi nghiem cua tang san pham (recsys/serve/) -- chon n_it tren VALIDATION, bao cao tren TEST.

    python scripts/exp_policy.py > docs/so-lieu-serve.md     # ~10 phut

Cau hoi: chon mo hinh theo so tuong tac cua user (Policy, B9) co hon dung mot mo
hinh cho moi user (B7) khong, va phuc vu user moi bang fold-in thay vi huan luyen
lai thi mat bao nhieu.

1. CHON n_it tren validation (checklist 2.1): cat lich su tung 1/4 so user xuong 1, 3,
   5, 10 tuong tac, cong lich su day du; chon n_it co trung binh nDCG@10 cua 5 kich ban
   cao nhat. Ket qua phai khop policy.N_IT -- lech thi canh bao.
2. BANG CHINH tren test, lich su day du: B9 canh B0, B4, B7, lay mau va toan danh muc.
3. USER MOI tren test: cat con 0, 1, 3, 5, 10 tuong tac, nhu exp_hybrid.py muc 5.
4. FOLD-IN so voi HUAN LUYEN LAI: user bi xoa han khoi train (lan fit 0 tuong tac cua
   muc 3), roi fold_in n tuong tac gan nhat. So voi muc 3 (n tuong tac do NAM TRONG
   train luc fit) va muc 2 (lich su day du). Kem thoi gian mot lan fold-in. Them doi
   chung cong bang cho lich su day du: fold-in tren chinh mo hinh da hoc user do.
5. VI DU goi y that cho ca ba tinh huong.

Mot lan fit B7 cho ca bon mo hinh: Popularity, BPR la thanh phan cua B7 (h.fallback,
h.cf), B9 boc B7 bang Policy.from_fitted. In Markdown ra stdout, tien do ra stderr.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data import movielens, tmdb
from recsys.data.split import leave_one_out, truncate_history
from recsys.eval import metrics
from recsys.eval.provenance import save_result
from recsys.eval.runner import MAIN_K, evaluate
from recsys.eval.stats import bootstrap_ci, is_significant, paired_diff_ci
from recsys.models.hybrid import Hybrid
from recsys.serve import policy as pol

K = MAIN_K
SEED = 42
OUT_DIR = Path("reports")
N_FOLDS = 4
N_KEEP_VAL = (1, 3, 5, 10)
N_KEEP = (0, 1, 3, 5, 10)
#: Ung vien n_it. 0 = B7 nguyen ban, inf = BPR cho moi user co lich su.
N_IT_GRID = (0, 1, 3, 5, 10, 20, 50, np.inf)

POP, BPR4, B7, B9 = "B0-Popularity", "B4-BPR", "B7-Hybrid", "B9-Policy"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def fmt_ci(ci) -> str:
    mean, lo, hi = ci
    return f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"


def fmt_diff(ci) -> str:
    mean, lo, hi = ci
    tag = "**có ý nghĩa**" if is_significant(ci) else "nhiễu"
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}] {tag}"


def fmt_n(n: float) -> str:
    return "∞" if np.isinf(n) else f"{n:g}"


def _save(df: pd.DataFrame, name: str, **info) -> None:
    save_result(df, OUT_DIR / name, seed=SEED, dataset="ml-latest-small", **info)


def _ndcg(model, split, u) -> float:
    """ndcg@K cua mot user, chep DUNG vong lap cua runner.evaluate (xao rng(u), sap on dinh)."""
    cand = split.candidates(u)
    s = np.asarray(model.score(u, cand), dtype=float)
    order = np.random.default_rng(u).permutation(len(cand))
    cand, s = cand[order], s[order]
    ranked = cand[np.argsort(-s, kind="stable")].tolist()
    return metrics.ndcg_at_k(ranked, {int(split.test[u])}, K)


def ndcg_nhanh(model, split) -> pd.Series:
    """ndcg@K theo user, bo recommend() (chi can cho coverage)."""
    return pd.Series({u: _ndcg(model, split, u) for u in split.users})


def _folds(split):
    rng = np.random.default_rng(SEED)
    return np.array_split(rng.permutation(np.array(split.users)), N_FOLDS)


def _cut(split, fold, n):
    cut = truncate_history(split, fold, n)
    return replace(cut, test={int(u): split.test[int(u)] for u in fold})


# ------------------------------------------------------------------ 1. chon --


def chon_n_it(val, meta) -> float:
    print("\n## 1. Chọn n_it trên validation (nDCG@10)\n")
    pu: dict[tuple, list] = {}
    kich_ban = [str(n) for n in N_KEEP_VAL] + ["day_du"]
    for n in N_KEEP_VAL:
        for fold in _folds(val):
            cut = _cut(val, fold, n)
            t = time.time()
            h = Hybrid(meta).fit(cut.train)
            for n_it in N_IT_GRID:
                s = ndcg_nhanh(pol.Policy.from_fitted(h, n_it), cut)
                pu.setdefault((n_it, str(n)), []).append(s)
            log(f"  val n = {n}, fold xong ({time.time() - t:.0f}s)")
    t = time.time()
    h = Hybrid(meta).fit(val.train)
    for n_it in N_IT_GRID:
        pu[(n_it, "day_du")] = [ndcg_nhanh(pol.Policy.from_fitted(h, n_it), val)]
    log(f"  val day du xong ({time.time() - t:.0f}s)")

    rows = []
    for n_it in N_IT_GRID:
        row = {"n_it": fmt_n(n_it)}
        for kb in kich_ban:
            row[kb] = float(pd.concat(pu[(n_it, kb)]).mean())
        row["trung_binh"] = float(np.mean([row[kb] for kb in kich_ban]))
        rows.append(row)
    df = pd.DataFrame(rows).set_index("n_it")
    best = N_IT_GRID[int(np.argmax(df["trung_binh"].to_numpy()))]
    _save(df.round(4), "exp_policy_1_chon_n_it.csv", n_folds=N_FOLDS)

    print("Cắt lịch sử của từng 1/4 số user validation xuống n tương tác gần nhất, đo trên "
          "chính 1/4 đó. Cột cuối là trung bình 5 kịch bản. n_it = 0 là B7 nguyên bản, "
          "n_it = ∞ là BPR cho mọi user có lịch sử.\n")
    print("| n_it | " + " | ".join(f"{k} tương tác" if k != "day_du" else "đầy đủ"
                                    for k in kich_ban) + " | trung bình |")
    print("|---|" + "---|" * (len(kich_ban) + 1))
    for name, r in df.iterrows():
        mark = "**" if name == fmt_n(best) else ""
        cells = " | ".join(f"{r[k]:.4f}" for k in kich_ban)
        print(f"| {mark}{name}{mark} | {cells} | {mark}{r['trung_binh']:.4f}{mark} |")
    print(f"\nChọn n_it = {fmt_n(best)}. User validation lịch sử đầy đủ có ít nhất 18 tương tác, "
          "nên mọi n_it từ 10 đến 17 cho cùng kết quả.")
    if best != pol.N_IT:
        print(f"\n> **Cảnh báo:** validation chọn {fmt_n(best)}, `policy.N_IT` đang là "
              f"{fmt_n(pol.N_IT)}. Sửa hằng số rồi chạy lại.")
        log(f"CANH BAO: chon n_it = {best}, policy.N_IT = {pol.N_IT}")
    return best


# ------------------------------------------------------------------ 2. test --


def bang_chinh(split, h, n_it) -> dict:
    print("\n## 2. Bảng chính trên test, lịch sử đầy đủ\n")
    models = {POP: h.fallback, BPR4: h.cf, B7: h, B9: pol.Policy.from_fitted(h, n_it)}
    pu, rows = {}, []
    for full in (False, True):
        for nm, m in models.items():
            t = time.time()
            r = evaluate(m, split, keep_per_user=True, full_catalog=full)
            pu[nm, full] = r.pop("per_user")
            rows.append({"giao_thuc": "toan_danh_muc" if full else "lay_mau", **r})
            log(f"  {nm} {'toan' if full else 'mau'} ({time.time() - t:.0f}s)")
    _save(pd.DataFrame(rows).set_index(["giao_thuc", "model"]).round(4),
          "exp_policy_2_bang_chinh.csv", n_it=float(n_it))

    b9 = models[B9]
    dem = pd.Series([b9.case(u) for u in split.users]).value_counts()
    print(f"Tình huống của {len(split.users)} user test theo lịch sử trong train: "
          + ", ".join(f"{k} {v}" for k, v in dem.items()) + ".\n")
    print("| Mô hình | giao thức | recall@10 | nDCG@10 | AUC | coverage@10 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        nm, full = r["model"], r["giao_thuc"] == "toan_danh_muc"
        d = pu[nm, full]
        print(f"| {nm} | {'toàn danh mục' if full else 'lấy mẫu'} | "
              f"{fmt_ci(bootstrap_ci(d[f'recall@{K}']))} | {fmt_ci(bootstrap_ci(d[f'ndcg@{K}']))} | "
              f"{r['auc']:.4f} | {r[f'coverage@{K}']:.4f} |")
    print("\n| B9 trừ | nDCG@10, lấy mẫu | nDCG@10, toàn danh mục |")
    print("|---|---|---|")
    for b in (B7, BPR4, POP):
        cells = " | ".join(fmt_diff(paired_diff_ci(pu[B9, f][f"ndcg@{K}"], pu[b, f][f"ndcg@{K}"]))
                           for f in (False, True))
        print(f"| {b} | {cells} |")
    # Kiem ndcg_nhanh khop evaluate, vi muc 1, 3, 4 dung no.
    nhanh = ndcg_nhanh(models[B9], split)
    lech = float((nhanh - pu[B9, False][f"ndcg@{K}"].reindex(nhanh.index)).abs().max())
    if lech > 1e-12:
        raise RuntimeError(f"ndcg_nhanh lech evaluate {lech}")
    return {nm: pu[nm, False][f"ndcg@{K}"] for nm in models}


# ---------------------------------------------------------------- 3. user moi --


def user_moi(split, meta, n_it, pu_full) -> tuple[dict, list]:
    print("\n## 3. User mới: cắt còn n tương tác gần nhất\n")
    names = [POP, BPR4, B7, B9]
    pu: dict[tuple, pd.Series] = {}
    rong: list = []  # lan fit 0 tuong tac cua tung fold, cho muc 4
    for n in N_KEEP:
        parts: dict[str, list] = {nm: [] for nm in names}
        for fold in _folds(split):
            cut = _cut(split, fold, n)
            t = time.time()
            h = Hybrid(meta).fit(cut.train)
            ms = {POP: h.fallback, BPR4: h.cf, B7: h, B9: pol.Policy.from_fitted(h, n_it)}
            for nm in names:
                parts[nm].append(ndcg_nhanh(ms[nm], cut))
            if n == 0:
                rong.append((fold, h))
            log(f"  test n = {n}, fold xong ({time.time() - t:.0f}s)")
        for nm in names:
            pu[nm, str(n)] = pd.concat(parts[nm])
    for nm in names:
        pu[nm, "day_du"] = pu_full[nm]
    levels = [str(n) for n in N_KEEP] + ["day_du"]
    _save(pd.DataFrame({f"{nm}|{lv}": pu[nm, lv].mean() for nm in names for lv in levels},
                       index=[f"ndcg@{K}"]).T.round(4),
          "exp_policy_3_user_moi.csv", n_folds=N_FOLDS, n_it=float(n_it))

    print(f"nDCG@10, lấy mẫu, đủ {len(split.users)} user, CI 95%. n_it = {fmt_n(n_it)}.\n")
    print("| giữ lại | " + " | ".join(names) + " | B9 − B7 | B9 − BPR | B9 − Popularity |")
    print("|---|" + "---|" * (len(names) + 3))
    for lv in levels:
        cells = " | ".join(fmt_ci(bootstrap_ci(pu[nm, lv])) for nm in names)
        diffs = " | ".join(fmt_diff(paired_diff_ci(pu[B9, lv], pu[b, lv])) for b in (B7, BPR4, POP))
        label = "đầy đủ" if lv == "day_du" else f"{lv} tương tác"
        print(f"| {label} | {cells} | {diffs} |")
    return pu, rong


# ---------------------------------------------------------------- 4. fold-in --


def fold_in(split, n_it, pu, rong, h_full) -> None:
    print("\n## 4. Fold-in so với huấn luyện lại\n")
    hist_all = {int(u): g for u, g in split.train.groupby("user_id")}
    # Doi chung cong bang cho lich su day du: fold-in tren CHINH lan fit da thay
    # user do. Lan fit 0 tuong tac thieu 1/4 so user (~25% du lieu) nen hang
    # "day du" o bang duoi tron hai hieu ung: fold-in va mat du lieu.
    base = pol.Policy.from_fitted(h_full, n_it)
    cung = pd.Series({int(u): _ndcg(base.fold_in(int(u), hist_all[int(u)]), split, int(u))
                      for u in split.users})
    log("  fold-in tren mo hinh day du: xong")
    levels = [str(n) for n in N_KEEP if n > 0] + ["day_du"]
    fi: dict[str, dict] = {lv: {} for lv in levels}
    ms: dict[str, list] = {lv: [] for lv in levels}
    for fold, h in rong:
        base = pol.Policy.from_fitted(h, n_it)
        for u in fold:
            u = int(u)
            for lv in levels:
                g = hist_all[u]
                g = g if lv == "day_du" else g.tail(int(lv))
                t = time.perf_counter()
                v = base.fold_in(u, g)
                ms[lv].append(time.perf_counter() - t)
                fi[lv][u] = _ndcg(v, split, u)
        log("  fold-in: fold xong")
    rows = []
    print("Mô hình fit trên train đã xóa hẳn 1/4 số user (lần fit 0 tương tác của mục 3), rồi "
          "fold-in n tương tác gần nhất của họ. \"Huấn luyện lại\" là B9 khi n tương tác đó "
          "nằm trong train lúc fit (mục 3, và mục 2 cho lịch sử đầy đủ). nDCG@10, lấy mẫu.\n")
    print("| lịch sử | huấn luyện lại | fold-in | fold-in − huấn luyện lại | "
          "thời gian fold-in, trung vị | p95 |")
    print("|---|---|---|---|---|---|")
    for lv in levels:
        s = pd.Series(fi[lv])
        ref = pu[B9, lv].reindex(s.index)
        t = np.array(ms[lv]) * 1000
        rows.append({"lich_su": lv, "huan_luyen_lai": ref.mean(), "fold_in": s.mean(),
                     "ms_trung_vi": np.median(t), "ms_p95": np.percentile(t, 95)})
        label = "đầy đủ" if lv == "day_du" else f"{lv} tương tác"
        print(f"| {label} | {fmt_ci(bootstrap_ci(ref))} | {fmt_ci(bootstrap_ci(s))} | "
              f"{fmt_diff(paired_diff_ci(s, ref))} | {np.median(t):.0f} ms | "
              f"{np.percentile(t, 95):.0f} ms |")
    ref = pu[B9, "day_du"].reindex(cung.index)
    rows.append({"lich_su": "day_du_cung_mo_hinh", "huan_luyen_lai": ref.mean(),
                 "fold_in": cung.mean(), "ms_trung_vi": np.nan, "ms_p95": np.nan})
    _save(pd.DataFrame(rows).set_index("lich_su").round(4), "exp_policy_4_fold_in.csv",
          n_folds=N_FOLDS, n_it=float(n_it))
    print("\nHàng \"đầy đủ\" ở trên trộn hai hiệu ứng: mô hình dùng cho fold-in fit trên train đã "
          "xóa 1/4 số user, tức thiếu khoảng 25% dữ liệu. Đối chứng công bằng: fold-in lịch sử "
          "đầy đủ trên CHÍNH mô hình đã học user đó (mục 2), đủ 610 user:\n")
    print("| | vector đã huấn luyện | fold-in | fold-in − đã huấn luyện |")
    print("|---|---|---|---|")
    print(f"| B9, lịch sử đầy đủ | {fmt_ci(bootstrap_ci(ref))} | {fmt_ci(bootstrap_ci(cung))} | "
          f"{fmt_diff(paired_diff_ci(cung, ref))} |")


# ---------------------------------------------------------------- 5. vi du --


def vi_du(split, h, n_it, titles) -> None:
    print("\n## 5. Ví dụ gợi ý thật, mỗi tình huống một ví dụ\n")
    base = pol.Policy.from_fitted(h, n_it)
    u = 1
    g = split.train[split.train["user_id"] == u]
    ten = lambda i: titles.get(int(i), str(i))  # noqa: E731
    for n in (0, 3, None):
        hist = g if n is None else g.tail(n)
        v = base.fold_in(u, hist)
        nhan = f"{len(hist)} tương tác" if n is not None else f"đủ {len(hist)} tương tác"
        print(f"**User {u}, {nhan}, tình huống `{v.case(u)}`**\n")
        for i in v.recommend(u, k=3):
            print(f"- {ten(i)} (nhánh `{v.branch(u, i)}`): \"{v.explain(u, i)}\"")
        print()


def main() -> None:
    t0 = time.time()
    ratings = movielens.load_ratings()
    movies = movielens.load_movies()
    titles = dict(zip(movies["item_id"].astype(int), movies["title"]))
    meta = tmdb.load_metadata()
    split = leave_one_out(ratings, seed=SEED)
    print(f"# Thí nghiệm B9: chọn mô hình theo tình huống (recsys/serve/)\n\n"
          f"ml-latest-small · seed {SEED} · {len(split.users)} user kiểm tra · "
          "B7 và các thành phần theo hằng số trong recsys/models/\n")

    n_it = chon_n_it(split.validation(), meta)
    h = Hybrid(meta, titles=titles).fit(split.train)
    pu_full = bang_chinh(split, h, n_it)
    pu, rong = user_moi(split, meta, n_it, pu_full)
    fold_in(split, n_it, pu, rong, h)
    vi_du(split, h, n_it, titles)
    log(f"Xong sau {(time.time() - t0) / 60:.0f} phut")


if __name__ == "__main__":
    main()
