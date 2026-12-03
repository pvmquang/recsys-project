"""Chay san pham goi y: API JSON + trang web.

    .venv/Scripts/python -m recsys.serve                # lan dau huan luyen ~1 phut
    .venv/Scripts/python -m recsys.serve --rebuild      # bo cache, huan luyen lai
    .venv/Scripts/python -m recsys.serve --port 8000

Mo http://127.0.0.1:8000. Danh gia moi ghi vao data/serve/danh_gia_moi.jsonl; lan
khoi dong sau duoc gop vao du lieu huan luyen (xem engine.py, VONG DOI DU LIEU).
"""

from __future__ import annotations

import argparse

from recsys.data import movielens, tmdb
from recsys.serve.api import create_app
from recsys.serve.engine import CACHE_DIR, LOG_FILE, Engine


def main() -> None:
    p = argparse.ArgumentParser(description="Sản phẩm gợi ý phim")
    p.add_argument("--dataset", default="ml-latest-small")
    p.add_argument("--rebuild", action="store_true", help="bỏ cache, huấn luyện lại")
    p.add_argument("--no-posters", action="store_true", help="không tải ảnh bìa từ TMDB")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    ratings = movielens.load_ratings(args.dataset)
    movies = tmdb.load_metadata(args.dataset)
    engine = Engine.build(
        ratings, movies,
        cache_path=CACHE_DIR / f"engine-{args.dataset}.pkl",
        log_path=LOG_FILE,
        rebuild=args.rebuild,
    )
    s = engine.status()
    print(f"{s['n_ratings']:,} đánh giá, {s['n_users_trained']} người dùng, "
          f"{s['n_movies']:,} phim, n_it = {s['n_it']:g}")
    app = create_app(engine, posters=not args.no_posters)
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
