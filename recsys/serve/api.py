"""API JSON cua san pham, va mot trang web dung chinh API do.

Moi xu ly nam o engine.Engine; day chi doc tham so, goi Engine, tra JSON.

    GET  /api/health                          trang thai, lan huan luyen, n_it
    GET  /api/movies/search?q=matrix          tim phim theo ten
    GET  /api/movies/<id>?user=1&k=10         chi tiet phim: TMDB, so lieu, phim tuong tu
    GET  /api/movies/<id>/similar?k=10        phim tuong tu (vua xem X)
    GET  /api/users/<id>/recommendations?k=10 goi y theo tinh huong cua user
    GET  /api/users/<id>/history              danh gia cua user
    POST /api/users                           tao user moi, body {"ratings": [...]}
    POST /api/users/<id>/ratings              cham them phim, tra goi y moi
    POST /api/recommend                       goi y cho khach, khong ghi lai gi

"ratings" la danh sach {"item_id": 318, "rating": 5}. Thieu rating thi tinh 5.

Trang web: "/" la trang goi y, "/phim/<id>" la trang chi tiet phim. Trang chi tiet
render phia server nen doc duoc khi tat JavaScript; JS chi them khoi "Voi ban".
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from recsys.serve.engine import Engine

POSTER_URL = "https://image.tmdb.org/t/p/w185"
#: Anh bia lon cho trang chi tiet. w185 phong to len ~300px se mo.
POSTER_URL_LON = "https://image.tmdb.org/t/p/w342"
#: CSS va font dung chung voi recsys.web.
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
K_MAX = 50


class BadRequest(ValueError):
    pass


def parse_ratings(body) -> list[tuple[int, float]]:
    """Body JSON -> [(item_id, rating)]. Sai dinh dang thi BadRequest."""
    if body is None:
        return []
    if not isinstance(body, dict):
        raise BadRequest("body phải là object JSON")
    items = body.get("ratings", [])
    if not isinstance(items, list):
        raise BadRequest("'ratings' phải là danh sách")
    out = []
    for x in items:
        try:
            out.append((int(x["item_id"]), float(x.get("rating", 5.0))))
        except (TypeError, KeyError, ValueError) as exc:
            raise BadRequest(f"phần tử sai dạng: {x!r}") from exc
    return out


def create_app(engine: Engine, posters: bool = True) -> Flask:
    app = Flask(__name__, static_folder=STATIC_DIR)
    app.config["ENGINE"] = engine
    app.json.ensure_ascii = False
    # Khai charset ro rang: thieu charset, Invoke-RestMethod cua PowerShell 5.1 doc
    # body theo ISO-8859-1 va chu tieng Viet thanh "Giá»ng" thay vi "Giống".
    app.json.mimetype = "application/json; charset=utf-8"

    def _k() -> int:
        k = request.args.get("k", default=10, type=int)
        return max(1, min(K_MAX, k))

    def _err(msg: str, code: int):
        return jsonify({"loi": msg}), code

    @app.errorhandler(BadRequest)
    def _bad(exc):
        return _err(str(exc), 400)

    @app.get("/")
    def home():
        return render_template("app.html", poster_url=POSTER_URL if posters else "")

    @app.get("/phim/<int:item_id>")
    def movie_page(item_id: int):
        try:
            m = engine.detail(item_id)
        except KeyError:
            return render_template("movie.html", m=None, item_id=item_id,
                                   poster_url="", poster_url_lon=""), 404
        return render_template("movie.html", m=m, item_id=item_id,
                               poster_url=POSTER_URL if posters else "",
                               poster_url_lon=POSTER_URL_LON if posters else "")

    @app.get("/api/movies/<int:item_id>")
    def movie_detail(item_id: int):
        try:
            return jsonify(engine.detail(item_id, user_id=request.args.get("user", type=int),
                                         k=_k()))
        except KeyError:
            return _err(f"không có phim {item_id}", 404)

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True, **engine.status()})

    @app.get("/api/movies/search")
    def search():
        return jsonify({"items": engine.search(request.args.get("q", ""), limit=_k())})

    @app.get("/api/movies/<int:item_id>/similar")
    def similar(item_id: int):
        try:
            return jsonify(engine.similar(item_id, k=_k()))
        except KeyError:
            return _err(f"không có phim {item_id}", 404)

    @app.get("/api/users/<int:user_id>/recommendations")
    def recommendations(user_id: int):
        try:
            return jsonify(engine.recommend(user_id, k=_k()))
        except KeyError:
            return _err(f"không có người dùng {user_id}", 404)

    @app.get("/api/users/<int:user_id>/history")
    def history(user_id: int):
        if not engine.has_user(user_id):
            return _err(f"không có người dùng {user_id}", 404)
        h = engine.history(user_id).sort_values("timestamp", ascending=False)
        return jsonify({"user_id": user_id, "items": [
            {**engine.movie(i), "rating": float(r)}
            for i, r in zip(h["item_id"].astype(int), h["rating"]) if int(i) in engine.movies
        ]})

    @app.post("/api/users")
    def create_user():
        ratings = parse_ratings(request.get_json(silent=True))
        u = engine.new_user(ratings)
        return jsonify(engine.recommend(u, k=_k())), 201

    @app.post("/api/users/<int:user_id>/ratings")
    def add_ratings(user_id: int):
        ratings = parse_ratings(request.get_json(silent=True))
        if not ratings:
            raise BadRequest("cần ít nhất một đánh giá")
        try:
            n = engine.add_ratings(user_id, ratings)
        except KeyError:
            return _err(f"không có người dùng {user_id}", 404)
        return jsonify({"da_ghi": n, **engine.recommend(user_id, k=_k())})

    @app.post("/api/recommend")
    def recommend_guest():
        ratings = parse_ratings(request.get_json(silent=True))
        return jsonify(engine.recommend_for(ratings, k=_k()))

    return app
