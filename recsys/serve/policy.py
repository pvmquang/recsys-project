"""Chon chien luoc goi y theo TINH HUONG cua tung user, va fold-in user moi.

VI SAO CAN TANG NAY
B0-B8 tra loi "mo hinh nao tot hon TRUNG BINH tren 610 user". San pham phai tra
loi cau khac: VOI USER NAY, dung gi. Bang cold-start cua B7 (docs/so-lieu-b7.md,
muc 5, nDCG@10, lay mau, test) cho thay khong mo hinh nao tot nhat o moi muc lich su:

    lich su   Popularity   BPR     B7      B7 - BPR
    0         0.361        0.044   0.361   +0.317, co y nghia
    1         0.361        0.437   0.426   -0.010, co y nghia
    3         0.361        0.466   0.456   -0.009, nhieu
    10        0.361        0.504   0.498   -0.006, nhieu
    day du    0.359        0.489   0.522   +0.033, co y nghia

Phan B7 thua BPR o user it lich su den tu NHANH PHIM MOI: B7 cham phim chua ai xem
bang phan vi noi dung, va mot so phim moi chen len tren phim dung. Khong den tu
alpha (docs/so-lieu-b7.md, muc "Phan B7 con kem BPR o user moi").

BA TINH HUONG
    MOI  0 tuong tac          -> Popularity (B0)
    IT   1..n_it tuong tac    -> BPR (B4) thuan, khong co nhanh phim moi
    DU   > n_it tuong tac     -> B7 day du: tron BPR + noi dung, phim moi qua B5
Ca ba mo hinh lay tu MOT lan fit B7 (h.fallback, h.cf, h). Policy khong huan luyen
them gi, nen gia cua no bang gia cua B7.

n_it chon tren validation (scripts/exp_policy.py, muc 1), ghi o N_IT.

FOLD-IN: PHUC VU USER KHONG CO TRONG LAN HUAN LUYEN
San pham co user moi dang ky, va user cu cham them phim sau lan huan luyen. Huan
luyen lai B7 mat ~48 giay (recsys/web/service.py), khong lam duoc moi request.
`fold_in()` tra mot BAN SAO chi phuc vu mot user:
    BPR      giu Q, b da hoc; hoc rieng vector p_u bang dung vong SGD cua BPR._epoch
             (cung lr, reg, so epoch, cung co lo theo ti le cap cua user trong lo).
    Noi dung ho so = tong co trong so vector phim da xem, dung ContentBased._weights.
             Day la cong thuc CHINH XAC cua B5, khong phai xap xi.
    B7       dung lai cong thuc tron va chuan hoa, tren hai mo hinh fold-in o tren.
Ban sao dung chung ma tran Q, X... voi mo hinh goc va KHONG ghi vao chung, nen nhieu
request chay song song duoc. Do chat luong fold-in so voi huan luyen lai: muc 4 cua
scripts/exp_policy.py.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

from recsys.base import Recommender
from recsys.models.bpr import BPR
from recsys.models.content import ContentBased
from recsys.models.hybrid import Hybrid

#: Ten tinh huong, tra ve boi Policy.case().
MOI, IT, DU = "moi", "it", "du"

#: Ten nhanh cham diem mot phim, tra ve boi Policy.branch(). Ba gia tri sau trung
#: voi recsys.models.hybrid.
CF = "bpr"
PHO_BIEN, NOI_DUNG, TRON, KHONG = "pho_bien", "noi_dung", "tron", "khong"

#: So tuong tac TOI DA cua tinh huong IT. CHON TREN VALIDATION (checklist 2.1):
#: scripts/exp_policy.py muc 1, docs/so-lieu-serve.md. Trung binh nDCG@10 cua 5 kich
#: ban (cat con 1, 3, 5, 10 tuong tac, va lich su day du):
#:   n_it = 0 (B7 nguyen ban) 0.4816 | 3: 0.4858 | 5: 0.4875 | 10: 0.4880
#:   20: 0.4879 | 50: 0.4878 | inf (BPR cho moi user co lich su) 0.4831
#: User validation lich su day du co >= 18 tuong tac, nen 10..17 cho cung ket qua.
#: 10 va 20 chenh 0.0001: chon gia tri o day khong quan trong bang viec CO nguong.
N_IT = 10

_COT = ["user_id", "item_id", "rating", "timestamp"]


class Policy(Recommender):
    """B9 -- chon Popularity, BPR hay B7 theo so tuong tac cua user. Xem module.

    metadata: bang phim cho nhanh noi dung (tmdb.load_metadata()), truyen cho B7.
    n_it: user co 1..n_it tuong tac dung BPR thuan. Doc moi lan score(), doi sau
        khi fit van dung -- script chon n_it dua vao dieu nay.
    hybrid: B7 chua fit de thay mac dinh (test dung mo hinh nho).
    """

    name = "B9-Policy"

    def __init__(
        self,
        metadata: pd.DataFrame | None = None,
        n_it: float = N_IT,
        hybrid: Hybrid | None = None,
        titles=None,
    ):
        if n_it < 0:
            raise ValueError("n_it phai >= 0")
        self.n_it = n_it
        self.h = hybrid if hybrid is not None else Hybrid(metadata, titles=titles)

    @classmethod
    def from_fitted(cls, h: Hybrid, n_it: float = N_IT) -> "Policy":
        """Boc mot B7 DA fit, khong huan luyen lai.

        Script do nhieu n_it tren cung mot lan fit B7. Policy.fit(train) cho dung
        ket qua nay vi _fit chi fit B7.
        """
        p = cls(hybrid=h, n_it=n_it)
        p.all_items_ = h.all_items_
        p.seen_ = h.seen_
        return p

    def _fit(self, train: pd.DataFrame) -> None:
        self.h.fit(train)
        # Danh muc cua B7 da gom phim chua ai xem (xem hybrid.py, MO RONG DANH MUC),
        # de tinh huong DU dua duoc phim moi len.
        self.all_items_ = self.h.all_items_

    # ------------------------------------------------------------ tinh huong --

    def n_history(self, user_id: int) -> int:
        return len(self.seen_.get(int(user_id), ()))

    def case(self, user_id: int) -> str:
        n = self.n_history(user_id)
        if n == 0:
            return MOI
        return IT if n <= self.n_it else DU

    def _model(self, user_id: int) -> Recommender:
        return {MOI: self.h.fallback, IT: self.h.cf, DU: self.h}[self.case(user_id)]

    # ---------------------------------------------------------------- score --

    def score(self, user_id: int, item_ids: np.ndarray) -> np.ndarray:
        return np.asarray(self._model(user_id).score(user_id, item_ids), dtype=float)

    def branch(self, user_id: int, item_id: int) -> str:
        """Nhanh quyet dinh diem cua (user, phim): pho_bien, bpr, tron, noi_dung, khong."""
        c = self.case(user_id)
        if c == DU:
            return self.h.branch(user_id, item_id)
        m = self.h.fallback if c == MOI else self.h.cf
        ok = np.isfinite(m.score(user_id, np.array([item_id]))[0])
        if not ok:
            return KHONG
        return PHO_BIEN if c == MOI else CF

    def explain(self, user_id: int, item_id: int) -> str:
        if self.case(user_id) == MOI:
            # Cau cua B7 cho user chua co lich su: "Ban chua co lich su xem. ..."
            return self.h.explain(user_id, item_id)
        return self._model(user_id).explain(user_id, item_id)

    # --------------------------------------------------------------- fold-in --

    def fold_in(self, user_id: int, history: pd.DataFrame, n_epochs: int | None = None) -> "Policy":
        """Ban sao chi phuc vu `user_id`, voi lich su `history`. Mo hinh goc khong doi.

        history: cot item_id, rating, timestamp (cot user_id neu co bi bo qua). Mot
            phim cham nhieu lan thi giu lan sau cung. Rong = user moi, tinh huong MOI.
        n_epochs: so epoch SGD cho vector BPR. Mac dinh bang so epoch luc huan luyen.

        Ban sao chi dung cho `user_id`; user khac tren ban sao deu la user moi.
        """
        u = int(user_id)
        hist = _chuan_hoa(history, u)
        h = copy.copy(self.h)
        h.cf = fold_in_bpr(self.h.cf, u, hist, n_epochs=n_epochs)
        h.content = fold_in_content(self.h.content, u, hist)
        items = set(int(i) for i in hist["item_id"])
        h.seen_ = {u: items} if items else {}
        h.n_hist_ = {u: len(items)}
        h.ref_ = {}  # thong ke chuan hoa cua ban goc thuoc user khac, khong dung chung
        p = copy.copy(self)
        p.h = h
        p.seen_ = h.seen_
        return p


def _chuan_hoa(history: pd.DataFrame, user_id: int) -> pd.DataFrame:
    """Bon cot chuan, mot dong moi phim (lan cham sau cung), sap theo thoi gian."""
    if len(history) == 0:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in _COT})
    df = history.assign(user_id=user_id)[_COT]
    df = df.sort_values("timestamp", kind="mergesort")
    df = df.drop_duplicates("item_id", keep="last")
    return df.reset_index(drop=True)


def fold_in_bpr(m: BPR, user_id: int, history: pd.DataFrame, n_epochs: int | None = None) -> BPR:
    """Ban sao cua BPR da fit, co vector rieng cho `user_id` hoc tu `history`.

    Q, b giu nguyen. Vector p_u hoc bang DUNG cap nhat cua BPR._epoch:
        p += lr * (sum g * (q_i - q_j) - reg * |lo| * p)
    Luc huan luyen, cac cap cua mot user rai deu tren cac lo `batch_size` cap, nen
    moi lo user do co khoang n * batch_size / tong_so_cap cap. Fold-in chia lo theo
    dung ti le do, de do lon cua p_u (va vi vay can bang giua p_u . q_i va bias b_i)
    giong vector hoc cung mo hinh. Khoi tao va lay mau theo seed cua mo hinh: cung
    lich su thi cung ket qua.

    Phim khong co trong luc huan luyen bi bo qua. Khong con phim nao thi p_u = 0, va
    diem chi con bias b_i -- gan nhu do pho bien (Spearman 0.949, docs/so-lieu-b4.md).
    """
    u = int(user_id)
    n_items, f = m.Q_.shape
    idx = np.array([m.iidx_[int(i)] for i in history["item_id"] if int(i) in m.iidx_], dtype=int)
    p = _vector_bpr(m, idx, m.n_epochs if n_epochs is None else n_epochs)

    v = copy.copy(m)
    v.users_ = np.array([u])
    v.uidx_ = {u: 0}
    v.P_ = p[None, :]
    # similar_seen() (cho explain) doc phim da xem tu dong cua R_.
    v.R_ = sparse.csr_matrix(
        (np.ones(len(idx)), (np.zeros(len(idx), dtype=int), idx)), shape=(1, n_items)
    )
    v.seen_ = {u: set(int(i) for i in history["item_id"])} if len(history) else {}
    return v


def _vector_bpr(m: BPR, idx: np.ndarray, n_epochs: int) -> np.ndarray:
    f = m.Q_.shape[1]
    if len(idx) == 0:
        return np.zeros(f)
    n_items = m.Q_.shape[0]
    rng = np.random.default_rng(m.seed)
    p = rng.normal(0, 0.1, f)
    lo_cua_user = max(1, int(np.ceil(len(idx) * m.batch_size / max(len(m.pos_u_), 1))))
    Qi, bi = m.Q_[idx], m.b_[idx]
    for _ in range(n_epochs):
        order = rng.permutation(len(idx))
        j = rng.integers(0, n_items, size=len(idx))
        bad = np.isin(j, idx)
        while bad.any():
            j[bad] = rng.integers(0, n_items, size=int(bad.sum()))
            bad = np.isin(j, idx)
        for lo in range(0, len(idx), lo_cua_user):
            s = order[lo : lo + lo_cua_user]
            d = Qi[s] - m.Q_[j[s]]
            x = bi[s] - m.b_[j[s]] + d @ p
            g = expit(-x)
            p = p + m.lr * (g @ d - m.reg * len(s) * p)
    return p


def fold_in_content(m: ContentBased, user_id: int, history: pd.DataFrame) -> ContentBased:
    """Ban sao cua B5 da fit, co ho so cho `user_id` tinh tu `history`.

    Cung trong so (_weights: binary/rating, half_life) va cung chuan hoa nhu
    ContentBased._fit, nen voi cung lich su diem bang dung diem cua B5.
    """
    u = int(user_id)
    n_rows = m.X_.shape[0]
    if len(history):
        rows = history["item_id"].map(m.row_)
        ok = rows.notna().to_numpy()
        w = m._weights(history).reindex(history.index).to_numpy()
        c = rows.to_numpy()[ok].astype(int)
        W = sparse.csr_matrix((w[ok], (np.zeros(len(c), dtype=int), c)), shape=(1, n_rows))
    else:
        W = sparse.csr_matrix((1, n_rows))
    P = (W @ m.X_).tocsr()
    norm = float(np.sqrt(P.multiply(P).sum()))
    P = P * (1.0 / norm) if norm > 0 else P
    P = sparse.csr_matrix(P)

    v = copy.copy(m)
    v.users_ = np.array([u])
    v.uidx_ = {u: 0}
    v.W_ = W
    v.norm_ = np.array([norm])
    v.P_ = P
    v.S_ = (m.X_ @ P.T).toarray()
    # X >= 0 (TF-IDF) nen "chung dac trung" <=> X . (P != 0) > 0, khong can ban nhi phan cua X.
    Pb = P.copy()
    Pb.data = (Pb.data != 0).astype(float)
    v.overlap_ = (m.X_ @ Pb.T).toarray() > 0
    v.seen_ = {u: set(int(i) for i in history["item_id"])} if len(history) else {}
    return v
