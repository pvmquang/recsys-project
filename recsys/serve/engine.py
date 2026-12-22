"""May phuc vu goi y: huan luyen tren TOAN BO du lieu, nhan danh gia moi, tra goi y.

KHAC WEB DEMO (recsys/web/) O DAU
Web demo huan luyen tren split.train (da giau phim cuoi cua moi user) de doi chieu
goi y voi phim user THUC SU xem tiep. San pham khong can giau gi: Engine huan luyen
tren moi danh gia co duoc, ke ca danh gia moi da ghi log tu lan chay truoc.

VONG DOI DU LIEU
    1. build(): ratings MovieLens + log danh gia moi -> fit Policy (B7 ben trong) va
       ItemKNN, ghi pickle kem dau van tay. Lan sau nap trong vai giay.
    2. Khi chay: user dang ky hoac cham them phim -> ghi vao `extra_` va them mot dong
       vao file log JSONL. Goi y cho user do dung Policy.fold_in, khong huan luyen lai.
    3. Lan khoi dong sau: log da doi nen dau van tay doi, build() huan luyen lai tren
       du lieu da gop. Danh gia moi tro thanh mot phan cua mo hinh.

PHIM TUONG TU (trang phim, "vua xem X")
ItemKNN (B1) tren toan bo du lieu: lang gieng cosine theo NGUOI XEM. Phim chua ai
xem khong co lang gieng, nen lui ve cosine noi dung cua B5 (cung ma tran X_).

File nay KHONG import Flask: test goi thang Engine voi du lieu do choi.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.models.knn import K_ITEM, ItemKNN
from recsys.serve.policy import CF, DU, IT, KHONG, MOI, NOI_DUNG, PHO_BIEN, TRON, Policy

_SRC = Path(__file__).resolve().parents[1]
DATA_DIR = _SRC.parent / "data"
CACHE_DIR = DATA_DIR / "cache" / "serve"
LOG_FILE = DATA_DIR / "serve" / "danh_gia_moi.jsonl"

_COT = ["user_id", "item_id", "rating", "timestamp"]

#: Nhan tren giao dien va API.
NHAN_TINH_HUONG = {MOI: "Người dùng mới", IT: "Ít lịch sử", DU: "Đủ lịch sử"}
NHAN_NHANH = {
    PHO_BIEN: "phổ biến",
    CF: "BPR",
    TRON: "BPR trộn nội dung",
    NOI_DUNG: "nội dung (phim mới)",
    KHONG: "",
}

_YEAR = re.compile(r"\s*\((\d{4})\)\s*$")
_ARTICLE = re.compile(r"^(.*), (The|A|An)$")

#: So ban fold-in giu trong bo nho. Moi ban ~ vai MB (cot diem noi dung, ban sao R_).
_SO_BAN_GIU = 64


def display_title(title: str) -> str:
    """'Matrix, The (1999)' -> 'The Matrix'."""
    t = _YEAR.sub("", str(title))
    m = _ARTICLE.match(t)
    return f"{m.group(2)} {m.group(1)}" if m else t


def read_log(path: Path | None) -> pd.DataFrame:
    """Doc file log JSONL. Dong hong (ghi dang do khi tat may) bi bo qua."""
    rows = []
    if path is not None and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                rows.append((int(d["user_id"]), int(d["item_id"]), float(d["rating"]),
                             int(d["timestamp"])))
            except (ValueError, KeyError, TypeError):
                continue
    return pd.DataFrame(rows, columns=_COT)


def read_logged_users(path: Path | None) -> set[int]:
    """Moi user_id xuat hien trong log, ke ca dong tao user chua cham phim nao.

    new_user() ghi mot dong chi co user_id. read_log bo qua dong nay vi thieu item_id,
    nen phai doc rieng: neu khong, sau khi khoi dong lai, ma cua user chua cham phim
    nao se bi cap cho nguoi khac trong khi trinh duyet van nho ma cu.
    """
    users: set[int] = set()
    if path is not None and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                users.add(int(json.loads(line)["user_id"]))
            except (ValueError, KeyError, TypeError):
                continue
    return users


def merge_ratings(base: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Gop hai bang danh gia. Mot cap (user, phim) cham nhieu lan thi giu lan SAU CUNG.

    build_matrix (recsys/models/knn.py) nem loi khi co cap trung, nen phai khu o day.
    """
    df = pd.concat([base[_COT], extra[_COT]], ignore_index=True)
    df = df.sort_values(["user_id", "timestamp"], kind="mergesort")
    return df.drop_duplicates(["user_id", "item_id"], keep="last").reset_index(drop=True)


def fingerprint(data: pd.DataFrame, extra: str = "") -> str:
    """Dau van tay cua (du lieu huan luyen, ma nguon mo hinh va tang serve)."""
    h = hashlib.sha256(extra.encode())
    h.update(pd.util.hash_pandas_object(data[_COT], index=False).to_numpy().tobytes())
    files = sorted((_SRC / "models").glob("*.py")) + sorted((_SRC / "serve").glob("*.py"))
    files += [_SRC / "base.py"]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


class Engine:
    """Moi thu san pham can: goi y theo tinh huong, ghi nhan danh gia, phim tuong tu.

    policy, knn: mo hinh DA fit tren `data`.
    movies: bang phim (item_id, title, genres, poster_path tuy chon), thuong la
        tmdb.load_metadata(). Chi phim trong bang nay moi cham diem va goi y duoc.
    log_path: file JSONL ghi danh gia moi. None = chi giu trong bo nho.
    known_users: user da tao o lan chay truoc (doc tu log). User nao chua co trong
        `data` (chua cham phim nao) van duoc coi la da biet, va ma moi cap sau ma lon
        nhat trong so nay.
    """

    def __init__(
        self,
        policy: Policy,
        knn: ItemKNN | None,
        movies: pd.DataFrame,
        data: pd.DataFrame,
        log_path: Path | None = None,
        info: Mapping | None = None,
        known_users: Iterable[int] = (),
    ):
        self.policy = policy
        self.knn = knn
        self.data = data
        self.log_path = Path(log_path) if log_path is not None else None
        self.info = dict(info or {})
        self.movies = _movie_table(movies)
        #: item_id -> thong tin TMDB cho trang chi tiet. Tach khoi `movies` de the
        #: phim tren luoi goi y khong mang theo tom tat va danh sach dien vien.
        self.details = _detail_table(movies)
        self.n_views = data["item_id"].value_counts().to_dict()
        self.mean_rating = data.groupby("item_id")["rating"].mean().to_dict()
        self.trained_users = set(int(u) for u in data["user_id"].unique())
        #: user_id -> lich su luc huan luyen, sap theo thoi gian.
        self._hist = {int(u): g for u, g in data.groupby("user_id")}
        #: user_id -> danh gia SAU lan huan luyen (dang ky moi, cham them).
        self.extra_: dict[int, pd.DataFrame] = {}
        self._lock = threading.Lock()
        self._views: OrderedDict[int, Policy] = OrderedDict()
        known = set(int(u) for u in known_users)
        for u in known - self.trained_users:
            self.extra_[u] = pd.DataFrame(columns=_COT).astype(float)
        self._next_id = max(self.trained_users | known, default=0) + 1

    # ------------------------------------------------------------- dung --

    @classmethod
    def build(
        cls,
        ratings: pd.DataFrame,
        movies: pd.DataFrame,
        cache_path: Path | None = None,
        log_path: Path | None = None,
        rebuild: bool = False,
        log: Callable[[str], None] = print,
    ) -> "Engine":
        """Huan luyen (hoac nap tu cache) tren ratings + log danh gia moi."""
        logged = read_log(log_path)
        logged = logged[logged["item_id"].isin(set(movies["item_id"].astype(int)))]
        data = merge_ratings(ratings, logged)
        known = read_logged_users(log_path)
        fp = fingerprint(data)
        if cache_path is not None and Path(cache_path).exists() and not rebuild:
            try:
                with Path(cache_path).open("rb") as fh:
                    saved = pickle.load(fh)
                if saved.get("fp") == fp:
                    log(f"Nạp mô hình từ {cache_path}")
                    return cls(saved["policy"], saved["knn"], movies, data, log_path,
                               saved["info"], known)
                log("Dữ liệu hoặc mã nguồn đã đổi, huấn luyện lại")
            except Exception as exc:  # file hong, pickle tu phien ban thu vien khac
                log(f"Không đọc được cache ({exc}), huấn luyện lại")

        titles = dict(zip(movies["item_id"].astype(int), movies["title"].astype(str)))
        t0 = time.perf_counter()
        policy = Policy(movies, titles=titles).fit(data)
        # explain() cua B5 tinh nhan dac trung lan dau goi (~ vai giay). Tinh truoc de
        # ban fold-in sao chep ket qua thay vi moi ban tinh lai.
        policy.h.content.labels_ = policy.h.content._labels()
        knn = ItemKNN(k=K_ITEM, titles=titles).fit(data)
        info = {
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fit_seconds": round(time.perf_counter() - t0, 1),
            "n_ratings": int(len(data)),
            "n_logged": int(len(logged)),
            "fingerprint": fp,
        }
        log(f"Huấn luyện xong sau {info['fit_seconds']} giây "
            f"({len(data):,} đánh giá, {len(logged)} từ log)")
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(cache_path).with_suffix(".tmp")
            with tmp.open("wb") as fh:
                pickle.dump({"fp": fp, "policy": policy, "knn": knn, "info": info}, fh,
                            protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(cache_path)
        return cls(policy, knn, movies, data, log_path, info, known)

    # ------------------------------------------------------------- phim --

    def movie(self, item_id: int) -> dict:
        m = self.movies.get(int(item_id))
        if m is None:
            raise KeyError(item_id)
        return {**m, "views": int(self.n_views.get(int(item_id), 0))}

    def detail(self, item_id: int, user_id: int | None = None, k: int = 10) -> dict:
        """Trang chi tiet: metadata TMDB, so lieu MovieLens, phim tuong tu.

        user_id: neu la user da biet thi them `cho_ban` = diem user da cham phim nay,
            hoac (chua cham) nhanh va cau giai thich cua Policy cho cap (user, phim).
            User la bi bo qua thay vi 404: trinh duyet co the nho ma user cua lan
            chay truoc, user moi chua cham phim nao mat khi khoi dong lai.
        Diem trung binh va so danh gia tinh tren du lieu luc huan luyen, giong `views`.
        """
        i = int(item_id)
        out = {**self.movie(i), **self.details.get(i, _CHI_TIET_RONG)}
        mean = self.mean_rating.get(i)
        out["n_danh_gia"] = int(self.n_views.get(i, 0))
        out["diem_tb"] = round(float(mean), 2) if mean is not None else None
        out["tuong_tu"] = self.similar(i, k=k)
        out["cho_ban"] = None
        if user_id is not None and self.has_user(int(user_id)):
            u = int(user_id)
            h = self.history(u)
            rated = h.loc[h["item_id"] == i, "rating"]
            ban = {"user_id": u, "da_cham": float(rated.iloc[-1]) if len(rated) else None,
                   "nhanh": None, "nhan_nhanh": "", "giai_thich": ""}
            if ban["da_cham"] is None:
                v = self._view(u)
                nhanh = v.branch(u, i)
                if nhanh != KHONG:
                    ban.update(nhanh=nhanh, nhan_nhanh=NHAN_NHANH.get(nhanh, nhanh),
                               giai_thich=v.explain(u, i))
            out["cho_ban"] = ban
        return out

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Phim co ten chua `query`, nhieu nguoi xem truoc."""
        q = query.strip().lower()
        if not q:
            return []
        hits = [i for i, m in self.movies.items() if q in m["title_full"].lower()]
        hits.sort(key=lambda i: (-self.n_views.get(i, 0), i))
        return [self.movie(i) for i in hits[:limit]]

    def similar(self, item_id: int, k: int = 10) -> dict:
        """Phim tuong tu `item_id`: theo nguoi xem (ItemKNN), phim moi thi theo noi dung."""
        item_id = int(item_id)
        self.movie(item_id)  # KeyError neu phim la
        knn = self.knn
        if knn is not None and item_id in knn.iidx_:
            row = knn.S_[knn.iidx_[item_id]]
            order = np.argsort(-row.data, kind="stable")[:k]
            pairs = [(int(knn.items_[row.indices[o]]), float(row.data[o])) for o in order]
            pairs = [(i, s) for i, s in pairs if i in self.movies]
            return {"item_id": item_id, "theo": "nguoi_xem", "items": [
                {**self.movie(i), "do_giong": round(s, 4)} for i, s in pairs]}
        ct = self.policy.h.content
        j = ct.row_.get(item_id)
        if j is None or not ct.has_feat_[j]:
            return {"item_id": item_id, "theo": "khong", "items": []}
        sim = (ct.X_ @ ct.X_[j].T).toarray().ravel()
        sim[j] = -np.inf
        order = np.argsort(-sim, kind="stable")[:k]
        pairs = [(int(ct.meta_items_[o]), float(sim[o])) for o in order if sim[o] > 0]
        pairs = [(i, s) for i, s in pairs if i in self.movies]
        return {"item_id": item_id, "theo": "noi_dung", "items": [
            {**self.movie(i), "do_giong": round(s, 4)} for i, s in pairs]}

    # -------------------------------------------------------- nguoi dung --

    def has_user(self, user_id: int) -> bool:
        u = int(user_id)
        return u in self.trained_users or u in self.extra_

    def history(self, user_id: int) -> pd.DataFrame:
        """Moi danh gia cua user: luc huan luyen + sau do. Cham lai thi giu lan sau."""
        u = int(user_id)
        parts = [g for g in (self._hist.get(u), self.extra_.get(u)) if g is not None]
        if not parts:
            return pd.DataFrame({c: pd.Series(dtype=float) for c in _COT})
        return merge_ratings(parts[0], parts[1]) if len(parts) == 2 else parts[0]

    def new_user(self, ratings: Iterable[tuple[int, float]] = ()) -> int:
        """Tao user moi, tuy chon kem vai danh gia ban dau. Tra ma user.

        Ghi mot dong chi co user_id vao log ngay luc tao (read_logged_users doc lai),
        de ma nay khong bi cap lai sau khi khoi dong lai, ke ca khi user chua cham gi.
        Dong nay khong doi du lieu huan luyen nen khong lam cache mat hieu luc.
        """
        with self._lock:
            u = self._next_id
            self._next_id += 1
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"user_id": u, "tao": int(time.time())}) + "\n")
            self.extra_[u] = pd.DataFrame(columns=_COT).astype(float)
        if ratings:
            self.add_ratings(u, ratings)
        return u

    def add_ratings(self, user_id: int, ratings: Iterable[tuple[int, float]]) -> int:
        """Ghi danh gia moi. Phim la bi bo qua, diem kep ve [0.5, 5]. Tra so dong da ghi.

        Ghi log truoc khi doi trang thai trong bo nho: may tat giua chung thi lan
        build() sau van co danh gia nay.
        """
        u = int(user_id)
        if not self.has_user(u):
            raise KeyError(u)
        now = int(time.time())
        rows = [
            (u, int(i), min(5.0, max(0.5, float(r))), now + n)
            for n, (i, r) in enumerate(ratings)
            if int(i) in self.movies
        ]
        if not rows:
            return 0
        df = pd.DataFrame(rows, columns=_COT)
        with self._lock:
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(dict(zip(_COT, r))) + "\n")
            old = self.extra_.get(u)
            self.extra_[u] = df if old is None or len(old) == 0 else merge_ratings(old, df)
            self._views.pop(u, None)
        return len(rows)

    # ------------------------------------------------------------ goi y --

    def _view(self, user_id: int) -> Policy:
        """Policy goc neu user khong doi gi tu luc huan luyen, nguoc lai ban fold-in."""
        u = int(user_id)
        if u in self.trained_users and len(self.extra_.get(u, ())) == 0:
            return self.policy
        with self._lock:
            v = self._views.get(u)
            if v is not None:
                self._views.move_to_end(u)
                return v
        v = self.policy.fold_in(u, self.history(u))
        with self._lock:
            self._views[u] = v
            while len(self._views) > _SO_BAN_GIU:
                self._views.popitem(last=False)
        return v

    def recommend(self, user_id: int, k: int = 10) -> dict:
        """Goi y cho mot user da biet (co trong du lieu hoac da tao bang new_user)."""
        t0 = time.perf_counter()
        u = int(user_id)
        if not self.has_user(u):
            raise KeyError(u)
        v = self._view(u)
        return self._answer(v, u, k, fold_in=v is not self.policy, t0=t0)

    def recommend_for(self, ratings: Iterable[tuple[int, float]], k: int = 10) -> dict:
        """Goi y cho khach chua dang ky, tu vai danh gia. Khong ghi lai gi."""
        t0 = time.perf_counter()
        now = int(time.time())
        rows = [(-1, int(i), min(5.0, max(0.5, float(r))), now + n)
                for n, (i, r) in enumerate(ratings) if int(i) in self.movies]
        hist = pd.DataFrame(rows, columns=_COT)
        return self._answer(self.policy.fold_in(-1, hist), -1, k, fold_in=True, t0=t0)

    def _answer(self, view: Policy, u: int, k: int, fold_in: bool, t0: float) -> dict:
        """`ms` tinh tu luc nhan request, gom ca fold-in."""
        case = view.case(u)
        n = view.n_history(u)
        items = [i for i in view.recommend(u, k=k) if int(i) in self.movies]
        out = []
        for rank, i in enumerate(items, 1):
            nhanh = view.branch(u, i)
            out.append({
                **self.movie(i),
                "rank": rank,
                "nhanh": nhanh,
                "nhan_nhanh": NHAN_NHANH.get(nhanh, nhanh),
                "giai_thich": view.explain(u, i),
                "phim_moi": int(i) not in self.n_views,
            })
        return {
            "user_id": u,
            "tinh_huong": case,
            "nhan": NHAN_TINH_HUONG[case],
            "ly_do": self._ly_do(case, n, view.n_it),
            "n_lich_su": n,
            "fold_in": fold_in,
            "goi_y": out,
            "ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    @staticmethod
    def _ly_do(case: str, n: int, n_it: float) -> str:
        if case == MOI:
            return ("Chưa có đánh giá nào, nên gợi ý phim nhiều người xem nhất. "
                    "Chấm vài phim để nhận gợi ý riêng.")
        if case == IT:
            return (f"Có {n} đánh giá, không quá {n_it:g}. Dùng BPR thuần: ở mức lịch sử này "
                    "BPR không kém mô hình lai, còn nhánh phim mới làm giảm độ chính xác.")
        return (f"Có {n} đánh giá, hơn {n_it:g}. Dùng mô hình lai: BPR trộn nội dung, "
                "phim chưa ai xem được chấm bằng nội dung.")

    def status(self) -> dict:
        return {
            **self.info,
            "n_users_trained": len(self.trained_users),
            "n_users_moi": sum(1 for u in self.extra_ if u not in self.trained_users),
            "n_danh_gia_moi": int(sum(len(g) for g in self.extra_.values())),
            "n_movies": len(self.movies),
            "n_it": self.policy.n_it,
        }


_CHI_TIET_RONG = {"directors": [], "cast": [], "keywords": [], "overview": "",
                  "tmdb_vote": None, "tmdb_id": None, "has_tmdb": False}


def _ds(x) -> list[str]:
    """Cot danh sach cua tmdb.load_metadata -> list[str]. NaN, None, chuoi rong -> []."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [str(v) for v in x if str(v)]
    return []


def _so(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _detail_table(movies: pd.DataFrame) -> dict[int, dict]:
    """Thong tin cho trang chi tiet. Bang thieu cot nao (du lieu do choi, chua co cache
    TMDB) thi cot do lay gia tri rong, khong nem loi."""
    out: dict[int, dict] = {}
    cols = set(movies.columns)
    for row in movies.drop_duplicates("item_id").to_dict("records"):
        tid = _so(row.get("tmdb_id")) if "tmdb_id" in cols else None
        overview = row.get("overview") if "overview" in cols else ""
        out[int(row["item_id"])] = {
            "directors": _ds(row.get("directors")),
            "cast": _ds(row.get("cast")),
            "keywords": _ds(row.get("keywords")),
            "overview": overview if isinstance(overview, str) else "",
            "tmdb_vote": _so(row.get("vote_average")) if "vote_average" in cols else None,
            "tmdb_id": int(tid) if tid is not None else None,
            "has_tmdb": bool(row.get("has_tmdb", False)),
        }
    return out


def _movie_table(movies: pd.DataFrame) -> dict[int, dict]:
    out: dict[int, dict] = {}
    has_poster = "poster_path" in movies.columns
    for row in movies.drop_duplicates("item_id").itertuples(index=False):
        full = str(row.title)
        m = _YEAR.search(full)
        genres = row.genres
        if isinstance(genres, str):
            genres = [] if genres == "(no genres listed)" else genres.split("|")
        poster = (getattr(row, "poster_path") or "") if has_poster else ""
        out[int(row.item_id)] = {
            "item_id": int(row.item_id),
            "title_full": full,
            "title": display_title(full),
            "year": m.group(1) if m else "",
            "genres": [str(g) for g in (genres or [])],
            "poster": poster if isinstance(poster, str) else "",
        }
    return out
