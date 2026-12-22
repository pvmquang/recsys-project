"""Chot tang san pham (recsys/serve/): Policy, fold-in, Engine, API.

Du lieu do choi giong test_hybrid: phim 1-4 Action, 5-8 Romance, phim 9 Action nhung
KHONG AI XEM (phim moi), phim 10 khong co dac trung va cung chua ai xem.
User 1 co 2 tuong tac, user 2 va 4 co 3, user 3 co 4. Voi n_it = 2: user 1 la IT.
"""

import json

import numpy as np
import pandas as pd
import pytest

from recsys.models.baselines import Popularity
from recsys.models.bpr import BPR
from recsys.models.content import ContentBased
from recsys.models.hybrid import Hybrid
from recsys.serve.engine import Engine, merge_ratings, read_log
from recsys.serve.policy import CF, DU, IT, MOI, NOI_DUNG, PHO_BIEN, Policy, fold_in_bpr

META = pd.DataFrame(
    {
        "item_id": list(range(1, 11)),
        "title": [f"Phim {i} ({1980 + i})" for i in range(1, 11)],
        "genres": [["Action"]] * 4 + [["Romance"]] * 4 + [["Action"], []],
        "directors": [[] for _ in range(10)],
        "cast": [[] for _ in range(10)],
        "keywords": [[] for _ in range(10)],
        "overview": [""] * 10,
    }
)

TRAIN = pd.DataFrame(
    [
        (1, 1, 5.0, 1), (1, 2, 4.0, 2),
        (2, 5, 5.0, 1), (2, 6, 4.0, 2), (2, 1, 3.0, 3),
        (3, 1, 4.0, 1), (3, 3, 4.0, 2), (3, 5, 4.0, 3), (3, 7, 4.0, 4),
        (4, 4, 4.0, 1), (4, 8, 4.0, 2), (4, 1, 4.0, 3),
    ],
    columns=["user_id", "item_id", "rating", "timestamp"],
)
ALL = np.arange(1, 11)


def b7() -> Hybrid:
    return Hybrid(
        content=ContentBased(META, fields=("genres",)),
        cf=BPR(factors=4, n_epochs=20, batch_size=4, seed=1),
        ramp="hang",
    )


def hoc(n_it=2) -> Policy:
    return Policy(hybrid=b7(), n_it=n_it).fit(TRAIN)


def lich_su(u: int) -> pd.DataFrame:
    return TRAIN[TRAIN["user_id"] == u]


# ------------------------------------------------------------------ Policy --


class TestTinhHuong:
    def test_chon_tinh_huong_theo_so_tuong_tac(self):
        p = hoc(n_it=2)
        assert p.case(999) == MOI
        assert p.case(1) == IT
        assert p.case(2) == DU and p.case(3) == DU

    def test_user_moi_dung_diem_popularity(self):
        p = hoc()
        pop = Popularity().fit(TRAIN).score(999, ALL)
        np.testing.assert_array_equal(p.score(999, ALL), pop)
        assert p.branch(999, 1) == PHO_BIEN

    def test_it_lich_su_dung_bpr_thuan_khong_co_phim_moi(self):
        p = hoc()
        np.testing.assert_array_equal(p.score(1, ALL), p.h.cf.score(1, ALL))
        assert np.isneginf(p.score(1, np.array([9]))[0])
        assert 9 not in p.recommend(1, k=10)
        assert p.branch(1, 3) == CF

    def test_du_lich_su_dung_b7_va_goi_y_duoc_phim_moi(self):
        p = hoc()
        np.testing.assert_array_equal(p.score(3, ALL), p.h.score(3, ALL))
        assert p.branch(3, 9) == NOI_DUNG
        assert 9 in p.all_items_

    def test_n_it_doi_sau_khi_fit_van_dung(self):
        p = hoc(n_it=2)
        p.n_it = 0
        np.testing.assert_array_equal(p.score(1, ALL), p.h.score(1, ALL))
        p.n_it = np.inf
        np.testing.assert_array_equal(p.score(3, ALL), p.h.cf.score(3, ALL))

    def test_boc_b7_da_fit_cho_dung_ket_qua_nhu_fit(self):
        a = hoc()
        b = Policy.from_fitted(b7().fit(TRAIN), n_it=2)
        for u in (1, 3, 999):
            np.testing.assert_array_equal(a.score(u, ALL), b.score(u, ALL))
            assert a.recommend(u) == b.recommend(u)

    def test_n_it_am_bi_tu_choi(self):
        with pytest.raises(ValueError):
            Policy(hybrid=b7(), n_it=-1)


class TestFoldIn:
    def test_khong_doi_mo_hinh_goc(self):
        p = hoc()
        P, Q, b = p.h.cf.P_.copy(), p.h.cf.Q_.copy(), p.h.cf.b_.copy()
        S = p.h.content.S_.copy()
        seen = {u: set(s) for u, s in p.seen_.items()}
        p.score(3, ALL)  # tao thong ke chuan hoa cho user 3 trong ban goc
        refs = set(p.h.ref_)
        v = p.fold_in(77, lich_su(3))
        v.recommend(77)
        np.testing.assert_array_equal(p.h.cf.P_, P)
        np.testing.assert_array_equal(p.h.cf.Q_, Q)
        np.testing.assert_array_equal(p.h.cf.b_, b)
        np.testing.assert_array_equal(p.h.content.S_, S)
        assert p.seen_ == seen
        assert set(p.h.ref_) == refs

    def test_noi_dung_khop_dung_b5_voi_cung_lich_su(self):
        p = hoc()
        v = p.fold_in(3, lich_su(3))
        np.testing.assert_allclose(v.h.content.score(3, ALL), p.h.content.score(3, ALL))

    def test_lich_su_rong_la_user_moi(self):
        p = hoc()
        v = p.fold_in(77, lich_su(999))
        assert v.case(77) == MOI
        np.testing.assert_array_equal(v.score(77, ALL), p.score(999, ALL))

    def test_khong_goi_y_lai_phim_da_cham(self):
        v = hoc().fold_in(77, lich_su(3))
        assert v.case(77) == DU
        assert not set(v.recommend(77, k=10)) & {1, 3, 5, 7}

    def test_cung_lich_su_cung_ket_qua(self):
        p = hoc()
        a = p.fold_in(77, lich_su(2)).score(77, ALL)
        b = p.fold_in(77, lich_su(2)).score(77, ALL)
        np.testing.assert_array_equal(a, b)

    def test_cham_lai_mot_phim_chi_tinh_mot_lan(self):
        h = pd.DataFrame({"item_id": [1, 1, 2], "rating": [2.0, 5.0, 4.0], "timestamp": [1, 5, 3]})
        v = hoc().fold_in(77, h)
        assert v.n_history(77) == 2
        assert v.case(77) == IT

    def test_chi_phim_chua_ai_xem_thi_bpr_con_bias(self):
        p = hoc()
        h = pd.DataFrame({"item_id": [9], "rating": [5.0], "timestamp": [1]})
        v = fold_in_bpr(p.h.cf, 77, h)
        np.testing.assert_array_equal(v.P_[0], 0)
        idx = np.array([p.h.cf.iidx_[i] for i in (1, 2)])
        np.testing.assert_allclose(v.score(77, np.array([1, 2])), p.h.cf.b_[idx])

    def test_vector_bpr_hoc_tu_lich_su(self):
        p = hoc()
        v = fold_in_bpr(p.h.cf, 77, lich_su(3))
        assert np.linalg.norm(v.P_[0]) > 0
        assert v.R_.nnz == 4


# ------------------------------------------------------------------ Engine --


def dung(tmp_path, **kw) -> Engine:
    # Policy mac dinh (BPR 64 chieu, 80 epoch) van chi vai giay tren 12 dong.
    return Engine.build(TRAIN, META, cache_path=tmp_path / "e.pkl",
                        log_path=tmp_path / "log.jsonl", log=lambda m: None, **kw)


@pytest.fixture
def eng(tmp_path) -> Engine:
    return dung(tmp_path)


class TestEngine:
    def test_user_cu_dung_vector_da_huan_luyen(self, eng):
        r = eng.recommend(3)
        assert r["fold_in"] is False
        assert r["tinh_huong"] in (IT, DU)
        assert not {m["item_id"] for m in r["goi_y"]} & {1, 3, 5, 7}

    def test_user_moi_chuyen_tinh_huong_khi_cham_them(self, eng):
        u = eng.new_user()
        assert u > 4
        assert eng.recommend(u)["tinh_huong"] == MOI
        eng.add_ratings(u, [(1, 5)])
        r = eng.recommend(u)
        assert r["tinh_huong"] == IT and r["fold_in"] is True
        assert 1 not in {m["item_id"] for m in r["goi_y"]}

    def test_user_cu_cham_them_thi_dung_fold_in(self, eng):
        eng.add_ratings(1, [(3, 4)])
        r = eng.recommend(1)
        assert r["fold_in"] is True
        assert r["n_lich_su"] == 3

    def test_bo_phim_la_va_kep_diem(self, eng):
        u = eng.new_user()
        assert eng.add_ratings(u, [(999, 5), (2, 9)]) == 1
        assert eng.history(u)["rating"].tolist() == [5.0]

    def test_user_la_nem_keyerror(self, eng):
        with pytest.raises(KeyError):
            eng.recommend(12345)
        with pytest.raises(KeyError):
            eng.add_ratings(12345, [(1, 5)])

    def test_khach_khong_duoc_ghi_lai(self, eng, tmp_path):
        r = eng.recommend_for([(5, 5), (6, 4)])
        assert r["tinh_huong"] == IT
        assert not (tmp_path / "log.jsonl").exists()
        assert eng.status()["n_users_moi"] == 0

    def test_ghi_log_roi_lan_sau_gop_vao_huan_luyen(self, tmp_path):
        e = dung(tmp_path)
        u = e.new_user([(5, 5), (6, 4)])
        log = read_log(tmp_path / "log.jsonl")
        assert sorted(log["item_id"]) == [5, 6] and set(log["user_id"]) == {u}
        e2 = dung(tmp_path)
        assert u in e2.trained_users
        assert e2.info["n_logged"] == 2
        assert e2.recommend(u)["fold_in"] is False

    def test_user_chua_cham_phim_khong_bi_cap_lai_ma_sau_khoi_dong(self, tmp_path):
        u = dung(tmp_path).new_user()
        e2 = dung(tmp_path)
        assert e2.has_user(u)
        assert e2.recommend(u)["tinh_huong"] == MOI
        assert e2.new_user() > u
        assert e2.info["n_logged"] == 0  # dong tao user khong phai danh gia

    def test_nap_cache_khi_du_lieu_khong_doi(self, tmp_path):
        dung(tmp_path)
        msgs = []
        Engine.build(TRAIN, META, cache_path=tmp_path / "e.pkl",
                     log_path=tmp_path / "log.jsonl", log=msgs.append)
        assert any("Nạp" in m for m in msgs)

    def test_phim_tuong_tu_theo_nguoi_xem_va_theo_noi_dung(self, eng):
        a = eng.similar(1)
        assert a["theo"] == "nguoi_xem" and a["items"]
        assert 1 not in {m["item_id"] for m in a["items"]}
        b = eng.similar(9)  # chua ai xem
        assert b["theo"] == "noi_dung"
        # Cung the loai Action dung truoc phim chi chung thap nien 1980.
        assert {m["item_id"] for m in b["items"][:4]} == {1, 2, 3, 4}
        # Phim 10 (1990) khong chung dac trung nao voi phim khac.
        assert eng.similar(10)["items"] == []

    def test_chi_tiet_phim_co_so_lieu_movielens_va_phim_tuong_tu(self, eng):
        d = eng.detail(1)
        assert d["title"] == eng.movie(1)["title"]
        # Phim 1 duoc cham 5, 3, 4, 4.
        assert d["n_danh_gia"] == 4 and d["diem_tb"] == 4.0
        assert d["directors"] == [] and d["cast"] == [] and d["tmdb_vote"] is None
        assert d["tuong_tu"]["theo"] == "nguoi_xem"
        assert d["cho_ban"] is None

    def test_chi_tiet_phim_chua_ai_xem(self, eng):
        d = eng.detail(9)
        assert d["n_danh_gia"] == 0 and d["diem_tb"] is None
        assert d["tuong_tu"]["theo"] == "noi_dung"

    def test_chi_tiet_lay_dao_dien_dien_vien_tu_tmdb(self, tmp_path):
        meta = META.copy()
        meta["directors"] = [["Dao Dien A"]] + [[] for _ in range(9)]
        meta["cast"] = [["Dien Vien B", "Dien Vien C"]] + [[] for _ in range(9)]
        meta["poster_path"] = ["/p1.jpg"] + [None] * 9
        meta["vote_average"] = [7.5] + [float("nan")] * 9
        meta["tmdb_id"] = [603] + [None] * 9
        e = Engine.build(TRAIN, meta, log=lambda m: None)
        d = e.detail(1)
        assert d["directors"] == ["Dao Dien A"]
        assert d["cast"] == ["Dien Vien B", "Dien Vien C"]
        assert d["poster"] == "/p1.jpg" and d["tmdb_vote"] == 7.5 and d["tmdb_id"] == 603
        assert e.detail(2)["tmdb_vote"] is None and e.detail(2)["tmdb_id"] is None

    def test_chi_tiet_voi_user_da_cham_va_chua_cham(self, eng):
        da = eng.detail(1, user_id=1)["cho_ban"]
        assert da["da_cham"] == 5.0 and da["giai_thich"] == ""
        chua = eng.detail(3, user_id=1)["cho_ban"]
        assert chua["da_cham"] is None
        # User 1 co 2 tuong tac < n_it mac dinh: nhanh BPR. Cau giai thich cua BPR tuy
        # du lieu (o day co the rong), trang chi tiet tu xu ly truong hop rong.
        assert chua["nhanh"] == CF and chua["nhan_nhanh"]
        assert isinstance(chua["giai_thich"], str)

    def test_chi_tiet_bo_qua_user_la_nhung_nem_loi_phim_la(self, eng):
        assert eng.detail(1, user_id=12345)["cho_ban"] is None
        with pytest.raises(KeyError):
            eng.detail(999)

    def test_cham_lai_giu_lan_sau_cung(self):
        a = pd.DataFrame([(1, 1, 2.0, 1)], columns=TRAIN.columns)
        b = pd.DataFrame([(1, 1, 5.0, 9)], columns=TRAIN.columns)
        assert merge_ratings(a, b)["rating"].tolist() == [5.0]

    def test_log_hong_bi_bo_qua(self, tmp_path):
        f = tmp_path / "log.jsonl"
        f.write_text(json.dumps({"user_id": 9, "item_id": 1, "rating": 4, "timestamp": 1})
                     + "\n{hong\n", encoding="utf-8")
        assert len(read_log(f)) == 1


# --------------------------------------------------------------------- API --


@pytest.fixture
def client(eng):
    pytest.importorskip("flask")
    from recsys.serve.api import create_app

    return create_app(eng, posters=False).test_client()


class TestApi:
    def test_trang_chu_va_health(self, client):
        assert client.get("/").status_code == 200
        assert client.get("/api/health").get_json()["ok"] is True

    def test_goi_y_user_va_404(self, client):
        r = client.get("/api/users/3/recommendations?k=3")
        assert r.status_code == 200 and len(r.get_json()["goi_y"]) <= 3
        assert client.get("/api/users/12345/recommendations").status_code == 404

    def test_tao_user_roi_cham_them(self, client):
        r = client.post("/api/users", json={"ratings": [{"item_id": 5, "rating": 5}]})
        assert r.status_code == 201
        u = r.get_json()["user_id"]
        assert r.get_json()["tinh_huong"] == IT
        r = client.post(f"/api/users/{u}/ratings", json={"ratings": [{"item_id": 6}]})
        assert r.get_json()["da_ghi"] == 1 and r.get_json()["n_lich_su"] == 2
        h = client.get(f"/api/users/{u}/history").get_json()["items"]
        assert {m["item_id"] for m in h} == {5, 6}

    def test_body_sai_tra_400(self, client):
        assert client.post("/api/users/1/ratings", json={"ratings": []}).status_code == 400
        assert client.post("/api/recommend", json={"ratings": [{"x": 1}]}).status_code == 400
        assert client.post("/api/recommend", json={"ratings": "abc"}).status_code == 400

    def test_khach_va_phim_tuong_tu(self, client):
        r = client.post("/api/recommend", json={"ratings": []}).get_json()
        assert r["tinh_huong"] == MOI
        assert client.get("/api/movies/1/similar").status_code == 200
        assert client.get("/api/movies/999/similar").status_code == 404
        assert client.get("/api/movies/search?q=phim 1").get_json()["items"]

    def test_api_chi_tiet_phim(self, client):
        r = client.get("/api/movies/1?user=1&k=2")
        assert r.status_code == 200
        d = r.get_json()
        assert d["cho_ban"]["da_cham"] == 5.0 and len(d["tuong_tu"]["items"]) <= 2
        assert client.get("/api/movies/1?user=abc").get_json()["cho_ban"] is None
        assert client.get("/api/movies/999").status_code == 404

    def test_trang_chi_tiet_phim(self, client):
        r = client.get("/phim/1")
        assert r.status_code == 200
        html = r.get_data(as_text=True)
        assert "Phim 1" in html and "Đạo diễn" in html and "/phim/" in html
        assert client.get("/phim/999").status_code == 404

    def test_trang_chi_tiet_thoat_ky_tu_html(self, tmp_path):
        pytest.importorskip("flask")
        from recsys.serve.api import create_app

        meta = META.copy()
        meta["directors"] = [["<script>x</script>"]] + [[] for _ in range(9)]
        e = Engine.build(TRAIN, meta, log=lambda m: None)
        html = create_app(e, posters=False).test_client().get("/phim/1").get_data(as_text=True)
        assert "<script>x</script>" not in html and "&lt;script&gt;" in html
