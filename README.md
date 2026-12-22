# Hệ gợi ý phim, đồ án IT4613

Hệ gợi ý phim demo trên dữ liệu MovieLens và TMDB, gợi ý riêng cho từng người kèm câu giải thích.
Hệ chọn kỹ thuật gợi ý theo số phim người dùng đã chấm. Nhờ vậy nó phục vụ được cả người mới
chưa chấm phim nào lẫn người đã có hàng trăm đánh giá.

## Chạy demo

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1             # kích hoạt venv, mỗi lần mở terminal mới
$env:PYTHONIOENCODING = "utf-8"        # script in đúng tiếng Việt, mỗi lần mở terminal mới
pip install -r requirements-lock.txt   # đúng phiên bản đã ghim, ba máy như nhau
pip install -e . --no-deps             # cài gói recsys, script import được từ mọi nơi

python -m recsys.serve                 # hệ gợi ý demo, mở http://127.0.0.1:8000
pytest -q                              # 327 test, không gọi mạng
```

Lần chạy đầu, hệ tự tải MovieLens và huấn luyện khoảng 35 giây. Các lần sau hệ nạp cache. Có
cache TMDB thì gợi ý dùng thêm đạo diễn, diễn viên, từ khóa và ảnh bìa, xem
[Metadata TMDB](#metadata-tmdb). Không có mạng thì thêm `--no-posters`.

Lệnh viết cho Windows PowerShell. PowerShell báo "running scripts is disabled" ở bước kích hoạt
thì chạy một lần `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, rồi kích hoạt lại. Trên
macOS hoặc Linux, kích hoạt bằng `source .venv/bin/activate` và đổi `\` thành `/` trong đường dẫn.

Kiểm tra từng chức năng theo [docs/huong-dan-su-dung.md](docs/huong-dan-su-dung.md).

Cài bằng `requirements-lock.txt`, **không** bằng `requirements.txt`. File thứ hai
chỉ ghim gói trực tiếp, còn gói kéo theo (`threadpoolctl`, `joblib`…) vẫn có thể
lệch giữa ba máy. Thêm thư viện mới thì sửa `requirements.txt`, cài, rồi ghim lại:
`pip freeze --exclude recsys | Set-Content requirements-lock.txt -Encoding ascii`. Không dùng
`>`: trong PowerShell 5.1, `>` ghi file theo UTF-16 và git sẽ coi file lock là file nhị phân.

GitHub Actions chạy `pytest` trên Ubuntu và Windows mỗi lần push lên `main` hoặc mở PR
([.github/workflows/test.yml](.github/workflows/test.yml)).

## Hệ gợi ý làm được gì

Hệ có bảy chức năng, dùng được trên trang web hoặc qua API JSON.

| Chức năng | Trên trang web | API |
|---|---|---|
| Gợi ý cho người đã có lịch sử | gõ mã người dùng, ví dụ 1 | `GET /api/users/<id>/recommendations` |
| Gợi ý cho người mới chưa chấm phim nào | nút "Tạo người dùng mới" | `POST /api/users` |
| Cập nhật gợi ý ngay khi chấm thêm phim, không huấn luyện lại | nút sao trên thẻ phim, ô "Chấm phim đã xem" | `POST /api/users/<id>/ratings` |
| Đưa phim chưa ai đánh giá vào danh sách | thẻ phim có nhánh "nội dung (phim mới)" | trường `phim_moi` |
| Giải thích từng gợi ý | câu dưới mỗi thẻ phim | trường `giai_thich` |
| Tìm phim tương tự | nút "phim tương tự" trên thẻ, ngăn bên phải trượt ra | `GET /api/movies/<id>/similar` |
| Xem chi tiết một phim | bấm tên phim, mở trang `/phim/<id>`: ảnh bìa, đạo diễn, diễn viên, phim tương tự | `GET /api/movies/<id>?user=` |

Mỗi lần gợi ý, trang ghi rõ người dùng thuộc tình huống nào và vì sao hệ chọn kỹ thuật đó.
Đánh giá mới ghi vào `data/serve/danh_gia_moi.jsonl`. Lần khởi động sau, hệ gộp chúng vào dữ
liệu và huấn luyện lại, nên đánh giá mới trở thành một phần của mô hình.

## Kiến trúc

```
 MovieLens (đánh giá, tên phim)   TMDB (đạo diễn, diễn viên,     log đánh giá mới
                                  từ khóa, ảnh bìa)              data/serve/*.jsonl
            |                              |                            |
            +------------------------------+----------------------------+
                                           |
                      Engine (recsys/serve/engine.py)
                      huấn luyện trên toàn bộ dữ liệu, cache, ghi log
                                           |
              +----------------------------+-----------------------------+
              |                                                          |
  Policy (recsys/serve/policy.py)                           ItemKNN (models/knn.py)
  chọn kỹ thuật theo số phim đã chấm                        phim tương tự
     0 phim      -> Popularity                              phim chưa ai xem: nội dung
     1-10 phim   -> BPR-MF, fold-in
     hơn 10 phim -> lai ghép BPR + nội dung
              |                                                          |
              +----------------------------+-----------------------------+
                                           |
                      API Flask (recsys/serve/api.py)
                      trang web (recsys/serve/templates/app.html)
```

`Engine` không import Flask, nên test gọi thẳng nó với dữ liệu đồ chơi. Mọi mô hình cài chung một
hợp đồng ở [recsys/base.py](recsys/base.py), xem [Thêm một mô hình](#thêm-một-mô-hình).

## Các kỹ thuật trong hệ

Hệ dùng năm kỹ thuật gợi ý. Mỗi kỹ thuật lo phần việc mà kỹ thuật khác làm kém. Căn cứ dưới đây
là nDCG@10 đo trên giao thức 1 phim đúng + 99 phim âm lấy mẫu, trừ chỗ ghi khác. Cách đo ở mục
[Đánh giá](#đánh-giá).

### Popularity: người dùng mới

Xếp phim theo số người đã đánh giá. Cài trong [recsys/models/baselines.py](recsys/models/baselines.py).

- **Vì sao dùng:** người chưa chấm phim nào không có tín hiệu cá nhân. Ở 0 tương tác, Popularity
  hơn BPR +0.317 nDCG@10.
- **Câu giải thích:** "Bạn chưa có lịch sử xem. Phim phổ biến, 329 người đã đánh giá".

### BPR-MF và fold-in: người có 1 đến 10 đánh giá

Phân rã ma trận người dùng và phim thành vector, chỉ học thứ tự: phim đã xem phải xếp trên phim
chưa xem. Học bằng SGD theo lô. Cài trong [recsys/models/bpr.py](recsys/models/bpr.py).

- **Siêu tham số chọn trên validation:** f = 64, lr = 0.1, reg = 0.01, 80 epoch.
- **Vì sao dùng:** với 1 tương tác, BPR hơn ALS +0.047 và hơn Popularity +0.076, đều có ý nghĩa.
  Ở mức lịch sử này lai ghép không giúp: lai ghép kém BPR −0.010 ở 1 tương tác.
- **Fold-in cho người mới:** giữ vector phim, chỉ học vector của người đó bằng đúng bước SGD lúc
  huấn luyện. Một lần fold-in mất 8 ms ở 1 tương tác, 46 ms ở lịch sử đầy đủ. Fold-in lịch sử đầy
  đủ được 0.5250, vector đã huấn luyện được 0.5215, chênh lệch là nhiễu.
- **Câu giải thích:** nêu các phim đã xem có vector gần phim gợi ý nhất.

### Nội dung TF-IDF trên metadata TMDB: phim mới

Mỗi phim là một vector TF-IDF từ thể loại, thập niên, đạo diễn, diễn viên và từ khóa. Hồ sơ người
dùng là tổng vector các phim đã xem, ưu tiên phim xem gần nhất. Điểm là cosine. Cài trong
[recsys/models/content.py](recsys/models/content.py).

- **Siêu tham số chọn trên validation:** trọng số `binary`, half_life 3, trọng số thể loại 1,
  đạo diễn 4. Tên người nối thành một token, xem [Metadata TMDB](#metadata-tmdb).
- **Vì sao dùng:** phim chưa ai đánh giá thì lọc cộng tác không chấm được. Khi phim test bị xóa
  khỏi train, Popularity và BPR về nDCG@10 bằng 0, nội dung vẫn được 0.252.
- **Vì sao không dùng một mình:** nội dung không biết độ phổ biến. Khi lấy mẫu, nó thua Popularity
  −0.103 nDCG@10. Hệ vì vậy chỉ dùng nó bên trong lai ghép.
- **Câu giải thích:** nêu đặc trưng chung và phim đã xem giống nhất, ví dụ "Vì bạn hay xem phim
  có: David Fincher".

### Lai ghép BPR với nội dung: người có hơn 10 đánh giá

Ghép ba nhánh. Phim BPR không chấm được, tức phim chưa ai xem, dùng điểm nội dung. Phần còn lại trộn
`(1 − α_u) · BPR + α_u · nội dung` trên thang phân vị của từng người, với `α_u = α · n / (n + c)`
tăng theo số tương tác n. Cài trong [recsys/models/hybrid.py](recsys/models/hybrid.py).

- **Siêu tham số chọn trên validation:** α = 0.1, c = 30.
- **Vì sao dùng:** khi lấy mẫu, lai ghép hơn BPR +0.033 nDCG@10, CI [+0.018, +0.047]. Trên toàn
  danh mục, chênh lệch này là nhiễu.
- **Phim mới lên được danh sách:** 26/41 phim chưa ai xem lọt vào top-10 của ít nhất một người.
- **Câu giải thích:** lấy từ nhánh đóng góp nhiều hơn vào điểm.

### ItemKNN: phim tương tự

Hai phim giống nhau khi có nhiều người cùng xem cả hai, đo bằng cosine. Phim chưa ai xem không có
láng giềng, nên lùi về cosine nội dung. Cài trong [recsys/models/knn.py](recsys/models/knn.py).

- **Siêu tham số chọn trên validation:** k = 80 láng giềng.
- **Vì sao dùng:** ItemKNN hơn UserKNN +0.055 nDCG@10, CI [+0.034, +0.074]. Láng giềng của một
  phim không phụ thuộc người đang xem, nên trả lời ngay câu "phim này giống phim nào".
- **Câu giải thích:** "Người xem phim này cũng xem", kèm độ giống.

### Policy: chọn kỹ thuật theo tình huống

`Policy` xếp mỗi người dùng vào một tình huống theo số phim đã chấm, rồi chọn kỹ thuật cho tình
huống đó. Cài trong [recsys/serve/policy.py](recsys/serve/policy.py). Ba kỹ thuật lấy từ một lần
huấn luyện lai ghép, nên Policy không huấn luyện thêm gì.

| tình huống | số phim đã chấm | kỹ thuật | căn cứ |
|---|---|---|---|
| Người dùng mới | 0 | Popularity | hơn BPR +0.317 |
| Ít lịch sử | 1 đến 10 | BPR, không có nhánh phim mới | lai ghép kém BPR −0.010 ở 1 tương tác |
| Đủ lịch sử | hơn 10 | lai ghép BPR + nội dung | hơn BPR +0.033 |

- **Ngưỡng `N_IT = 10` chọn trên validation**, theo trung bình nDCG@10 của 5 kịch bản cắt lịch
  sử. N_IT = 10, 20, 50 chênh nhau dưới 0.0003.
- Ở 1 tương tác, Policy hơn lai ghép dùng một mình +0.010, có ý nghĩa. Ở 3 đến 10 tương tác, phần
  hơn là nhiễu.

### Các kỹ thuật đã thử nhưng không dùng

Nhóm cài và đo thêm bốn kỹ thuật. Chúng không vào hệ vì không làm tốt hơn kỹ thuật hệ đang dùng ở
cùng làn: lai ghép (0.5215) ở lịch sử đầy đủ, BPR ở 1 đến 10 tương tác. Số dưới đây là nDCG@10,
lấy mẫu 99 phim âm.

| Kỹ thuật | Vì sao không dùng |
|---|---|
| UserKNN (Pearson) | Lịch sử đầy đủ 0.4214, thấp hơn lai ghép. Thấp hơn BPR ở 1, 3, 5, 10 tương tác. Với 1 tương tác, không có láng giềng nào |
| ALS, phân rã ma trận implicit | Lịch sử đầy đủ 0.5003, thấp hơn lai ghép. Thấp hơn BPR ở 1, 3, 5, 10 tương tác, kém −0.047 ở 1 tương tác |
| Luật kết hợp theo phiên | Lịch sử đầy đủ 0.4780, thấp hơn lai ghép. Thấp hơn BPR ở 1, 3, 5, 10 tương tác. Mỗi lần huấn luyện mất 218 giây |
| LightGCN | Lịch sử đầy đủ 0.5112, thấp hơn lai ghép, chưa đo CI cho cặp này. Kém BPR −0.029 ở 1 tương tác, phần hơn BPR ở 3 và 10 tương tác là nhiễu. Huấn luyện lâu gấp 12 lần BPR |

Số liệu đầy đủ của cả chín mô hình ở [docs/so-sanh-ky-thuat.md](docs/so-sanh-ky-thuat.md).

## API JSON

Body của các lệnh POST có dạng `{"ratings": [{"item_id": 318, "rating": 5}]}`. Thiếu `rating`
thì tính 5.

| đường dẫn | làm gì |
|---|---|
| `GET /api/users/<id>/recommendations?k=10` | gợi ý kèm tình huống, lý do, nhánh và câu giải thích |
| `POST /api/users` | tạo người dùng mới, có thể kèm đánh giá ban đầu |
| `POST /api/users/<id>/ratings` | chấm thêm phim, trả gợi ý mới |
| `GET /api/users/<id>/history` | đánh giá của người dùng |
| `POST /api/recommend` | gợi ý cho khách, không ghi lại gì |
| `GET /api/movies/<id>/similar` | phim tương tự |
| `GET /api/movies/<id>?user=1&k=10` | chi tiết phim: metadata TMDB, số đánh giá, phim tương tự; có `user` thì thêm điểm đã chấm hoặc câu giải thích |
| `GET /api/movies/search?q=` | tìm phim theo tên |
| `GET /api/health` | lần huấn luyện, số đánh giá, ngưỡng |

Gọi từ PowerShell bằng `Invoke-RestMethod`, ví dụ ở mục 6 của
[docs/huong-dan-su-dung.md](docs/huong-dan-su-dung.md).

## Đánh giá

Mọi kỹ thuật được đo ngoại tuyến trên cùng một lần chia dữ liệu. Phim chấm cuối cùng của mỗi người
được giấu đi làm tập kiểm tra. Mô hình phải xếp phim đó lên cao giữa 1 phim đúng và 99 phim lấy
mẫu. Siêu tham số chọn trên phim áp chót (validation), không chọn trên tập kiểm tra. `seed = 42`.

Bài toán là dự đoán phim người dùng sẽ chấm tiếp theo, không phải phim họ thích: 16,2% phim kiểm
tra bị chấm dưới 3 sao.

### Kết quả đánh giá (ml-latest-small, seed 42)

```powershell
python scripts\run_eval.py        # bảng dưới, thêm --full-catalog để đo trên toàn danh mục
python scripts\so_lieu_slide.py   # kèm CI 95%
```

| Mô hình | recall@10 | ndcg@10 | MRR | AUC | coverage@10 |
|---|---|---|---|---|---|
| B0-Random | 0.1180 | 0.0538 | 0.0561 | 0.4956 | 0.4664 |
| B0-Popularity | 0.5967 | 0.3590 | 0.3019 | 0.8315 | 0.0126 |
| B1-ItemKNN (k=80) | 0.6803 | 0.4761 | 0.4225 | 0.8342 | 0.0749 |
| B2-UserKNN (k=40) | 0.6443 | 0.4214 | 0.3647 | 0.8310 | 0.0288 |
| B3-MF implicit (f=32) | 0.7279 | 0.5003 | 0.4386 | 0.8605 | 0.1006 |
| B4-BPR (f=64) | 0.7328 | 0.4886 | 0.4239 | 0.8858 | 0.0911 |
| B5-Content (TMDB) | 0.4869 | 0.2563 | 0.2067 | 0.8052 | 0.2788 |
| B6-Rules (luật theo phiên) | 0.7213 | 0.4780 | 0.4131 | 0.8689 | 0.1069 |
| B7-Hybrid (BPR + B5, α theo lịch sử) | **0.7656** | **0.5215** | **0.4561** | **0.9170** | 0.0983 |
| B8-LightGCN (K=4) | 0.7574 | 0.5112 | 0.4436 | 0.8858 | 0.1055 |

**Cả bảng này đo trên 1 phim đúng + 99 phim âm lấy mẫu.** Trên toàn danh mục, chênh lệch nDCG@10
co lại khoảng 8 lần. B7 vẫn hơn Popularity (+0.019 nDCG@10, CI [+0.007, +0.031]) nhưng hòa MF và BPR.

**Kiểm tra bằng Random không phát hiện lỗi khung đo.** Qua 10 seed: recall@10 = 0.101 ± 0.012,
AUC = 0.503 ± 0.012, khớp kỳ vọng 0.10 và 0.50.

Giao thức chi tiết, CI ghép cặp, đo người mới, phim mới và từng thí nghiệm chọn siêu tham số ở
[docs/so-sanh-ky-thuat.md](docs/so-sanh-ky-thuat.md). Mỗi thí nghiệm có một script riêng:

| script | nội dung | số liệu |
|---|---|---|
| `scripts\exp_knn.py` | ItemKNN, UserKNN: chọn k, theo nhóm người dùng | [so-sanh-ky-thuat.md](docs/so-sanh-ky-thuat.md) |
| `scripts\exp_giao_thuc.py` | toàn danh mục, AUC, người mới | [so-lieu-dot-2.md](docs/so-lieu-dot-2.md) |
| `scripts\exp_mf.py` | ALS | [so-lieu-b3.md](docs/so-lieu-b3.md) |
| `scripts\exp_bpr.py` | BPR-MF | [so-lieu-b4.md](docs/so-lieu-b4.md) |
| `scripts\exp_content.py` | nội dung, cần cache TMDB | [so-lieu-b5.md](docs/so-lieu-b5.md) |
| `scripts\exp_rules.py` | luật kết hợp | [so-lieu-b6.md](docs/so-lieu-b6.md) |
| `scripts\exp_hybrid.py` | lai ghép, cần cache TMDB | [so-lieu-b7.md](docs/so-lieu-b7.md) |
| `scripts\exp_lightgcn.py` | LightGCN | [so-lieu-b8.md](docs/so-lieu-b8.md) |
| `scripts\exp_policy.py` | Policy: chọn N_IT, fold-in | [so-lieu-serve.md](docs/so-lieu-serve.md) |

## Công cụ đánh giá: web demo đối chiếu mô hình

Đây là công cụ nội bộ để xem từng mô hình gợi ý gì, không phải sản phẩm. Nó giấu phim cuối của mỗi
người, nên thấy được mô hình nào gợi ý trúng phim người đó thực sự xem tiếp.

```powershell
python -m recsys.web                       # 9 mô hình, mở http://127.0.0.1:5000
python -m recsys.web --models b0,b1,b4,b5  # ít mô hình, lần đầu khoảng 1 phút
python -m recsys.web --no-posters          # không tải ảnh bìa từ TMDB, dùng khi offline
```

Lần đầu, công cụ huấn luyện 9 mô hình trên tập train của leave-one-out seed 42 và ghi cache vào
`data/cache/web/` (khoảng 390 MB). Lần đo ngày 25/11/2026 mất khoảng 16 phút, phần lớn cho B6 và
B8. Từ lần thứ hai, server khởi động trong 8 giây. Sửa file trong `recsys/models/` thì cache tự
bị bỏ và huấn luyện lại. Mã nguồn ở [recsys/web/](recsys/web/), phần xử lý không phụ thuộc Flask
nằm ở `service.py`.

- **Trang người dùng:** lịch sử trong train, phim người đó thực sự xem tiếp theo và top-10 của từng
  mô hình kèm câu giải thích. Gợi ý trúng phim bị giấu được tô màu.
- **Hạng của phim bị giấu** tính theo cả hai giao thức, 100 ứng viên và toàn danh mục.
- **Trang so sánh:** top-10 của mọi mô hình cạnh nhau cho cùng một người dùng.
- **Người dùng mới:** tìm phim, chấm điểm, nhận gợi ý từ B0, B1, B2, B5, B6, thêm B7 nếu chọn.

## Metadata TMDB

```powershell
python scripts\fetch_tmdb.py --limit 20   # thử nhanh 20 phim trước
python scripts\fetch_tmdb.py              # tải hết (~40 phút, chạy một lần)
python scripts\fetch_tmdb.py --report     # xem cache đang phủ được bao nhiêu
```

Cache ghi kiểu JSONL ở `data/cache/tmdb_movies.jsonl`, **nối tiếp được**:
đứt mạng ở phim thứ 5.000 thì chạy lại chỉ tải 4.724 phim còn lại.

**Chưa có TMDB key vẫn chạy được.** `movies.csv` của MovieLens đã có sẵn
thể loại, đủ để bắt đầu bậc B5 ngay hôm nay — 9.708/9.742 phim có ít nhất
một thể loại. Có cache TMDB thì bổ sung thêm diễn viên, đạo diễn, từ khóa.

Cột `has_tmdb` nói rõ từng phim có metadata TMDB hay không. Không có cột này
thì phim *thiếu* dữ liệu trông y hệt phim có dữ liệu *rỗng*, và B5 sẽ báo
"phim này không giống phim nào" cho một thứ thật ra là thiếu metadata.

### Một sửa lỗi có chủ ý so với repo tham khảo

Repo gốc đưa thẳng tên người vào `CountVectorizer`, nên `James Cameron` bị
tách thành `james` + `cameron`. Hậu quả: mọi phim có diễn viên tên Chris,
John hay Lee đều tương đồng giả với nhau. `tmdb._token()` nối tên lại thành
một token — `chris_evans` và `chris_pratt` là hai token khác hẳn nhau.

Đã đo ở `scripts/exp_content.py` (mục 3): tách tên như repo gốc làm nDCG@10 của B5
giảm từ 0.256 xuống 0.200. Chênh lệch +0.057, CI 95% [+0.040, +0.074].

## Thêm một mô hình

Toàn bộ chín bậc B0–B8 cài đặt chung một hợp đồng ở [`recsys/base.py`](recsys/base.py):

```python
class MyModel(Recommender):
    name = "B3-MF"

    def _fit(self, train): ...                    # train: user_id, item_id, rating, timestamp
    def score(self, user_id, item_ids): ...       # trả mảng điểm, cao = gợi ý trước
    def explain(self, user_id, item_id): ...      # câu giải thích (chuẩn đầu ra M2)
```

`recommend()` được suy ra từ `score()`, không cần viết lại. Viết xong thì
thêm một dòng vào `MODELS` trong `scripts/run_eval.py` là đo được ngay.

**Đừng đổi hợp đồng này sau tuần 2.** Mỗi lần đổi là phải sửa lại mọi bậc
đã viết xong, và ba nhánh đang làm song song sẽ không khớp nhau.

Mô hình có siêu tham số thì chọn trên validation, theo cách `exp_knn.py` (thí
nghiệm 3) chọn k:

```python
val = split.validation()                              # tương tác áp chót
for k in (...):
    evaluate(Model(k).fit(val.train), val)            # chọn ở đây
evaluate(Model(k_tot).fit(split.train), split)        # báo cáo ở đây
```

## Cấu trúc

```
recsys/
  base.py              hợp đồng chung — đọc file này trước
  data/movielens.py    tải + nạp dữ liệu, nối sang TMDB qua links.csv
  data/tmdb.py         metadata TMDB có cache; chuỗi đặc trưng cho B5
  data/split.py        leave-one-out theo thời gian, validation, cắt lịch sử
  eval/metrics.py      P@K, R@K, MAP, MRR, nDCG, AUC, coverage
  eval/runner.py       evaluate() một mô hình, compare() nhiều mô hình
  eval/stats.py        khoảng tin cậy bootstrap theo user
  eval/provenance.py   ghi CSV kèm .meta.json: seed, git commit, phiên bản thư viện
  models/baselines.py  B0 — Popularity, Random
  models/knn.py        B1 — Item-KNN · B2 — User-KNN (Pearson), k đã chọn
  models/mf.py         B3 — phân rã ma trận ALS, implicit và explicit
  models/bpr.py        B4 — BPR-MF, xếp hạng theo cặp, SGD theo lô
  models/content.py    B5 — nội dung, hồ sơ user TF-IDF từ metadata
  models/rules.py      B6 — luật kết hợp theo phiên, khai phá bằng mlxtend
  models/hybrid.py     B7 — lai ghép: Popularity, BPR, nội dung theo nhánh
  models/lightgcn.py   B8 — LightGCN, lan truyền trên đồ thị user-phim, numpy thuần
  web/service.py       web demo: nạp hoặc huấn luyện mô hình có cache, gợi ý, người dùng mới
  web/app.py           web demo: các trang Flask; chạy bằng python -m recsys.web
  serve/policy.py      B9 — chọn Popularity, BPR hay B7 theo số tương tác; fold-in user mới
  serve/engine.py      sản phẩm: huấn luyện trên toàn bộ dữ liệu, log đánh giá mới, phim tương tự
  serve/api.py         sản phẩm: API JSON và trang web; chạy bằng python -m recsys.serve
scripts/run_eval.py    CLI chạy so sánh
scripts/fetch_tmdb.py  tải metadata TMDB về cache
scripts/exp_knn.py     ba thí nghiệm của bậc B1/B2, chọn k trên validation
scripts/exp_giao_thuc.py  toàn danh mục, tách AUC, cold-start (checklist 2.4/2.5/2.8)
scripts/exp_mf.py      thí nghiệm B3: chọn siêu tham số, bảng test, cold-start
scripts/exp_bpr.py     thí nghiệm B4: như B3, thêm thiên lệch phổ biến
scripts/exp_content.py thí nghiệm B5: như B4, thêm phim mới, nối tên người
scripts/exp_rules.py   thí nghiệm B6: cắt phiên, min_support, cách chấm điểm, user mới
scripts/exp_hybrid.py  thí nghiệm B7: chọn α, phim mới, user mới kể cả 0 tương tác
scripts/exp_lightgcn.py  thí nghiệm B8: chọn K, đóng góp của đồ thị, phổ biến, user mới
scripts/exp_policy.py  thí nghiệm B9: chọn N_IT, so với B7 và BPR, fold-in so với huấn luyện lại
scripts/so_lieu_slide.py  mọi số cho slide, kèm CI 95% (in Markdown)
tests/                 chốt độ đo, phép chia, runner, CI, metadata, KNN, MF, BPR, B5-B9, web, sản phẩm (327 test)
docs/huong-dan-su-dung.md  tự kiểm tra mọi chức năng, từ cài đặt tới API
docs/so-sanh-ky-thuat.md  căn cứ chọn kỹ thuật: bảng chính, giao thức, từng mô hình B0-B8
docs/checklist.md      việc cần sửa, chia đợt, có người phụ trách
docs/so-lieu-slide.md  số liệu và câu cần sửa cho từng slide
docs/so-lieu-dot-2.md  số liệu và kết luận của 2.4, 2.5, 2.8
docs/so-lieu-b3.md     số liệu và kết luận của B3
docs/so-lieu-b4.md     số liệu và kết luận của B4
docs/so-lieu-b5.md     số liệu và kết luận của B5
docs/so-lieu-b6.md     số liệu và kết luận của B6
docs/so-lieu-b7.md     số liệu và kết luận của B7
docs/so-lieu-b8.md     số liệu và kết luận của B8
docs/so-lieu-serve.md  số liệu và kết luận của B9 (sản phẩm)
```

## Mã nguồn và dữ liệu tái sử dụng

| Thành phần | Nguồn |
|---|---|
| MovieLens | GroupLens Research |
| TMDB API | The Movie Database |
| `pandas`, `scikit-learn`, `PyTorch`, `implicit`, `mlxtend`, `Flask` | thư viện mã nguồn mở |
| `End-to-End-Movie-Recommendation-System` | [KalyanM45](https://github.com/KalyanM45/End-to-End-Movie-Recommendation-System), GPL v3 — dùng làm **baseline được đo đạc**, không phải nền tảng |

Repo tham khảo nằm ngoài dự án này và không được sửa. Nó cài đặt đúng một
kỹ thuật (tương đồng cosine giữa phim theo diễn viên/đạo diễn/thể loại),
không có người dùng, không có lịch sử xem, không có đánh giá chất lượng —
tương ứng bậc B5 và còn thiếu phần hồ sơ người dùng.

## Khóa API

Chép `.env.example` thành `.env` rồi điền `TMDB_API_KEY`. File `.env` đã nằm
trong `.gitignore`. Không nhúng khóa vào JavaScript như repo tham khảo — ai
mở trang web cũng đọc được và dùng hết quota của nhóm.
