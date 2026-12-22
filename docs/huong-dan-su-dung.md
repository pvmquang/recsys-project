# Hướng dẫn tự kiểm tra dự án từ đầu đến cuối

Tài liệu này đi qua mọi chức năng của dự án theo thứ tự: cài đặt, đo mô hình, web demo, sản phẩm
và API. Mỗi bước ghi lệnh cần chạy và kết quả cần thấy. Các kết quả mẫu đo ngày 08/12/2026 trên
`ml-latest-small`, seed 42.

Lệnh viết cho Windows PowerShell, chạy từ thư mục gốc của dự án, gọi Python bằng
`.venv\Scripts\python`. Mỗi lần mở terminal mới, chạy lệnh sau trước để script in đúng tiếng Việt:

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

Biến này giữ đến khi đóng terminal. Dùng Git Bash thì đổi `\` thành `/` trong đường dẫn và đặt
`PYTHONIOENCODING=utf-8` ngay trước lệnh Python.

## 1. Cài đặt và chạy test

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-lock.txt
.venv\Scripts\pip install -e . --no-deps
.venv\Scripts\python -m pytest -q
```

Cần thấy: `327 passed`, mất vài giây, không gọi mạng. Test dùng dữ liệu đồ chơi, nên test qua
chưa chứng minh mô hình chạy đúng trên dữ liệu thật. Các bước sau kiểm phần đó.

## 2. Dữ liệu

MovieLens tự tải về `data/raw/` ở lần đầu chạy bất kỳ script nào. Không cần làm gì thêm.

Metadata TMDB (diễn viên, đạo diễn, từ khóa, ảnh bìa) là tùy chọn. Không có TMDB thì B5 và B7
chỉ dùng thể loại của MovieLens, và trang web không có ảnh bìa.

```powershell
Copy-Item .env.example .env                           # rồi điền TMDB_API_KEY vào .env
.venv\Scripts\python scripts\fetch_tmdb.py --report   # xem cache đang phủ bao nhiêu phim
.venv\Scripts\python scripts\fetch_tmdb.py            # tải hết, khoảng 40 phút, nối tiếp được
```

Ảnh bìa tải trực tiếp từ máy chủ ảnh của TMDB khi mở trang, nên cần mạng. Không có mạng thì
thêm `--no-posters` khi chạy web demo hoặc sản phẩm.

## 3. Đo bảng so sánh B0-B8

```powershell
.venv\Scripts\python scripts\run_eval.py
.venv\Scripts\python scripts\run_eval.py --full-catalog
.venv\Scripts\python scripts\run_eval.py --out reports\bang.csv
```

Lệnh đầu xếp hạng 1 phim đúng giữa 99 phim âm lấy mẫu. Lệnh thứ hai xếp phim đúng giữa mọi phim
user chưa xem. Lệnh thứ ba ghi CSV kèm file `.meta.json` chứa commit và seed.

Cần thấy ba điều sau:

- Bảng in ra khớp bảng "Kết quả đánh giá" trong README.
- B0-Random có recall@10 quanh 0.10 và AUC quanh 0.50. Lệch xa hai số này là khung đo lỗi, không phải mô hình lỗi.
- Trên toàn danh mục, mọi con số thấp hơn nhiều và chênh lệch giữa các mô hình co lại.

Lệnh này huấn luyện lại cả 10 mô hình. Chưa đo thời gian chạy trọn, riêng B8 mất khoảng 380 giây.

Số cho slide, kèm CI 95%:

```powershell
.venv\Scripts\python scripts\so_lieu_slide.py
```

So với [so-lieu-slide.md](so-lieu-slide.md). Các cột số phải trùng.

## 4. Web demo: đối chiếu mô hình trên tập test

Web demo giấu phim cuối cùng của mỗi user khỏi dữ liệu huấn luyện. Nhờ vậy ta thấy được từng mô
hình có gợi ý trúng phim người đó thực sự xem tiếp hay không.

```powershell
.venv\Scripts\python -m recsys.web
```

Lần đầu huấn luyện 9 mô hình, khoảng 16 phút. Lần sau nạp cache trong khoảng 8 giây. Sửa file
trong `recsys/models/` thì cache tự bị bỏ. Muốn thử nhanh thì chỉ nạp vài mô hình:
`--models b0,b1,b4,b5`, lần đầu khoảng 1 phút.

Mở http://127.0.0.1:5000 khi dòng `Running on` hiện ra, rồi làm lần lượt các bước dưới.

### 4.1 Trang chủ

Cần thấy năm chip user mẫu, chọn theo số phim trong train: #53 (19 phim), #283, #384, #141 và
#414 (2697 phim). Bảng bên dưới liệt kê 9 mô hình kèm cách mỗi mô hình xử lý người dùng mới.

Gõ một mã từ 1 đến 610 rồi bấm Xem, hoặc bấm Ngẫu nhiên.

### 4.2 Trang một user: thấy gợi ý trúng

Mở http://127.0.0.1:5000/user/81?model=b7.

- Cột trái có phim bị giấu "Twelve Monkeys", viền vàng.
- Trong lưới gợi ý của B7, Twelve Monkeys đứng hạng 03, cũng viền vàng, kèm nhãn "Phim xem tiếp theo".
- Hai ô số cho hạng của phim đó trong 100 ứng viên và trên toàn danh mục.

Những user khác có B7 gợi ý trúng trong top 10: 192, 494, 574, 335, 388, 12. Tính trên cả 610
user, B7 trúng trong top 10 toàn danh mục ở 51 user (8,4%).

Bấm các chip B0 đến B8 phía trên để đổi mô hình. Cần thấy hạng của phim bị giấu đổi theo, và mỗi
thẻ phim có một câu giải thích riêng của mô hình đó. B3, B4, B8 giải thích theo phim đã xem, B5
theo thể loại và người làm phim, B6 theo luật "xem A thì xem B".

### 4.3 Trang một user: không trúng

Mở http://127.0.0.1:5000/user/1?model=b7. Phim bị giấu là "20 Dates", B7 xếp nó hạng 31/100 và
2486/9493 trên toàn danh mục. Không viền vàng ở thẻ nào. Đây là trường hợp thường gặp: một user
chỉ là một mẫu, kết luận so sánh nằm ở bảng có CI.

Một số mô hình có thể không gợi ý gì cho một user. Trang khi đó báo mô hình trả điểm −∞ vì không
có bằng chứng, thay vì đoán bừa.

### 4.4 Trang so sánh

Bấm "So sánh mọi mô hình" hoặc mở http://127.0.0.1:5000/user/81/compare. Cần thấy top 10 của 9 mô
hình đặt cạnh nhau, ô trúng tô vàng. Rê chuột lên một ô để xem câu giải thích. Hai dòng cuối là
hạng của phim bị giấu theo từng mô hình.

### 4.5 Người dùng mới

Bấm "Người dùng mới" trên thanh điều hướng.

1. Gõ `matrix` vào ô tìm, bấm Tìm. Bấm Thêm ở "The Matrix (1999)".
2. Tìm thêm vài phim, ví dụ `pulp`, `star wars`. Mỗi phim mặc định 5 sao, đổi điểm bằng ô chọn.
3. Bấm "Gợi ý". Các mô hình B0, B1, B2, B5, B6 chạy, tổng khoảng 6 giây.
4. Đánh dấu ô "Thêm B7 Lai ghép" rồi bấm lại để có cả B7, thêm khoảng 1 phút.

Cần thấy: không mô hình nào gợi ý lại phim đã chọn. Danh sách phim chọn nằm trên URL, nên chép URL
gửi người khác sẽ ra cùng kết quả. B3, B4, B8 không có ở trang này, vì muốn có vector cho người mới
thì phải huấn luyện lại cả mô hình.

### 4.6 Lỗi

Mở http://127.0.0.1:5000/user/99999. Cần thấy trang 404 "Không tìm thấy". Gõ mã không có ở trang
chủ thì thấy dòng báo lỗi màu đỏ dưới ô nhập.

## 5. Sản phẩm: gợi ý theo tình huống (B9)

Sản phẩm khác web demo ở ba điểm. Nó huấn luyện trên toàn bộ dữ liệu, không giấu phim nào. Nó
chọn mô hình theo số phim user đã chấm. Đánh giá mới được ghi lại và dùng cho lần huấn luyện sau.

| số phim đã chấm | tình huống hiển thị | mô hình dùng |
|---|---|---|
| 0 | Người dùng mới | Popularity |
| 1 đến 10 | Ít lịch sử | BPR thuần |
| hơn 10 | Đủ lịch sử | B7 lai ghép |

```powershell
.venv\Scripts\python -m recsys.serve
```

Lần đầu huấn luyện khoảng 35 giây, lần sau nạp cache. Mở http://127.0.0.1:8000.

### 5.1 User có sẵn

Trang mở user 1. Cần thấy tiêu đề "#1", nhãn "Đủ lịch sử", "232 đánh giá", "vector đã huấn luyện"
và thời gian trả lời tính bằng ms. Cột trái có 12 đánh giá gần nhất. Lưới bên phải có 10 gợi ý,
mỗi thẻ ghi nhánh ("BPR trộn nội dung") và câu giải thích.

Thanh trên cùng ghi số đánh giá, số user, thời điểm huấn luyện và ngưỡng `n_it = 10`.

### 5.2 Đi qua ba tình huống với một user mới

Đây là bước kiểm chính của sản phẩm.

1. Bấm "Tạo người dùng mới". Cần thấy mã mới (611 ở lần đầu), nhãn "Người dùng mới". Gợi ý đầu là
   Forrest Gump, giải thích "Bạn chưa có lịch sử xem. Phim phổ biến, 329 người đã đánh giá".
2. Gõ `matrix` vào ô "Chấm phim đã xem", bấm 5★ ở "The Matrix". Cần thấy thông báo "Đã ghi 5★",
   nhãn đổi sang "Ít lịch sử", "1 đánh giá", "fold-in". Gợi ý đầu đổi thành "The Lord of the
   Rings: The Two Towers", giải thích "Giống các phim bạn đã xem: Matrix, The (1999)".
3. Chấm thêm 10 phim bằng ô tìm hoặc bằng nút sao trên thẻ gợi ý. Đến đánh giá thứ 11, nhãn đổi
   sang "Đủ lịch sử" và lý do ghi "Có 11 đánh giá, hơn 10. Dùng mô hình lai".

Mỗi lần chấm, phim vừa chấm biến khỏi lưới gợi ý và xuất hiện trong "Lịch sử gần nhất".

Chấm thêm cho user có sẵn (ví dụ user 1) thì nhãn chuyển từ "vector đã huấn luyện" sang "fold-in":
sản phẩm tính lại vector của user đó mà không huấn luyện lại mô hình.

### 5.3 Phim tương tự và trang chi tiết phim

Bấm "phim tương tự" dưới một thẻ gợi ý. Ngăn bên phải trượt ra với 10 phim tương tự và độ giống.
Tiêu đề nhỏ ghi "Người xem phim này cũng xem" khi lấy từ ItemKNN. Bấm ✕, bấm ra ngoài hoặc Esc để
đóng.

Bấm tên phim trên thẻ, trong ngăn, trong lịch sử hoặc kết quả tìm để mở trang chi tiết
`/phim/<id>`. Ví dụ http://127.0.0.1:8000/phim/2571 cần thấy:

- ảnh bìa The Matrix, năm 1999, thể loại và tóm tắt tiếng Anh từ TMDB;
- đạo diễn Lana Wachowski, Lilly Wachowski; diễn viên Keanu Reeves, Laurence Fishburne và 3 người
  khác;
- 278 lượt đánh giá, điểm trung bình 4.2/5 trên MovieLens, điểm TMDB 8.3/10;
- khối "Với bạn": user 1 đã chấm phim này 5★, kèm nút sao để chấm lại;
- 10 phim tương tự, đầu tiên là Fight Club.

Mở một phim user đang chọn chưa chấm, ví dụ /phim/318 với user 1. Khối "Với bạn" ghi nhánh
"BPR trộn nội dung" và câu "Giống các phim bạn đã xem: Pulp Fiction (1994), Seven (a.k.a. Se7en)
(1995), Schindler's List (1993)". Chấm ở đây thì đánh giá được ghi như khi chấm trên trang chính.

Các số trên đúng với máy mới cài, chưa có đánh giá nào trong `data/serve/danh_gia_moi.jsonl`.
Đánh giá đã ghi được gộp vào lần huấn luyện sau, nên số lượt đánh giá và câu giải thích có thể đổi.

Phim chưa ai đánh giá thì phim tương tự lấy theo nội dung. Trong dữ liệu có 18 phim như vậy, ví dụ
/phim/6849 "Scrooge (1970)": trang ghi "Giống về nội dung" và "Chưa ai chấm".

### 5.4 Nhớ user và lưu đánh giá

Tải lại trang: sản phẩm mở lại user vừa dùng (lưu trong trình duyệt). Gõ mã khác vào ô "Mã người
dùng" rồi Enter để đổi user.

Đánh giá mới ghi vào `data/serve/danh_gia_moi.jsonl`, mỗi dòng một đánh giá. Tắt server rồi chạy
lại: dữ liệu đổi nên sản phẩm huấn luyện lại, và user 611 thành user đã huấn luyện. Lúc tạo user,
file này cũng nhận một dòng chỉ có mã user. Nhờ vậy user chưa chấm phim nào vẫn giữ mã sau khi
khởi động lại, và mã đó không bị cấp cho người khác. Dòng này không làm sản phẩm huấn luyện lại.

## 6. API JSON

Mở trực tiếp các đường dẫn GET trên trình duyệt, hoặc dùng `Invoke-RestMethod` trong một cửa sổ
PowerShell thứ hai khi server sản phẩm đang chạy. Trong PowerShell 5.1, `curl` là tên tắt của
`Invoke-WebRequest`, không phải curl thật. Muốn dùng curl thật thì gõ `curl.exe`.

```powershell
$api = "http://127.0.0.1:8000/api"
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/movies/search?q=matrix&k=3" | ConvertTo-Json -Depth 5
Invoke-RestMethod "$api/users/1/recommendations?k=3" | ConvertTo-Json -Depth 5
Invoke-RestMethod "$api/users/1/history" | ConvertTo-Json -Depth 5
Invoke-RestMethod "$api/movies/2571/similar?k=3" | ConvertTo-Json -Depth 5
Invoke-RestMethod "$api/movies/6849/similar?k=3" | ConvertTo-Json -Depth 5
Invoke-RestMethod "$api/movies/318?user=1&k=3" | ConvertTo-Json -Depth 5
```

`ConvertTo-Json -Depth 5` in lại kết quả dạng JSON. Thiếu nó thì PowerShell rút gọn các mảng lồng
nhau thành `{...}`.

Cần thấy: `n_ratings` là 100836 cộng số đánh giá đã ghi. Phim 2571 trả `"theo": "nguoi_xem"`, gần
nhất là Fight Club. Phim 6849 trả `"theo": "noi_dung"`. Phim 318 trả đạo diễn Frank Darabont
và `cho_ban` của user 1: `da_cham` rỗng, `nhanh` là `tron`, kèm câu giải thích.

Các lệnh POST nhận body `{"ratings": [{"item_id": ..., "rating": ...}]}`. Thiếu `rating` thì tính 5.

```powershell
$json = @{ Method = "Post"; ContentType = "application/json" }
Invoke-RestMethod "$api/users" @json -Body '{"ratings": []}'
Invoke-RestMethod "$api/users/611/ratings" @json -Body '{"ratings": [{"item_id": 2571, "rating": 5}]}'
Invoke-RestMethod "$api/recommend" @json -Body '{"ratings": [{"item_id": 2571}]}'
```

Dòng đầu gom hai tham số dùng chung vào `$json`, rồi `@json` truyền chúng cho từng lệnh. Lệnh tạo
user trả `user_id`. Đã tạo user trên trang web thì mã sẽ lớn hơn 611, nên thay 611 ở lệnh sau bằng
mã vừa nhận. Lệnh ghi đánh giá trả gợi ý mới kèm `da_ghi = 1`. Lệnh cuối gợi ý cho khách, không
ghi lại gì, `user_id` là -1.

Kiểm tra lỗi. Gặp mã lỗi thì PowerShell ném ngoại lệ, nên bắt lại để in mã HTTP:

```powershell
try { Invoke-RestMethod "$api/users/99999/recommendations" } catch { $_.Exception.Response.StatusCode.value__ }        # 404
try { Invoke-RestMethod "$api/users/1/ratings" @json -Body '{"ratings": []}' } catch { $_.Exception.Response.StatusCode.value__ }  # 400
```

## 7. Thí nghiệm chọn siêu tham số (tùy chọn)

Mỗi script chọn siêu tham số trên validation, báo cáo trên test, và in Markdown để so với file
số liệu tương ứng trong `docs/`. Các script chạy lâu, chỉ cần khi muốn tái tạo số.

| script | nội dung | thời gian | so với |
|---|---|---|---|
| `exp_knn.py` | B1, B2: chọn k, theo nhóm user | khoảng 1 phút | [so-sanh-ky-thuat.md](so-sanh-ky-thuat.md), mục B1/B2 |
| `exp_giao_thuc.py` | toàn danh mục, tách AUC, cold-start | 3-5 phút | [so-lieu-dot-2.md](so-lieu-dot-2.md) |
| `exp_mf.py` | B3 | 15-20 phút | [so-lieu-b3.md](so-lieu-b3.md) |
| `exp_bpr.py` | B4 | 20-30 phút | [so-lieu-b4.md](so-lieu-b4.md) |
| `exp_content.py` | B5, cần cache TMDB | 15-20 phút | [so-lieu-b5.md](so-lieu-b5.md) |
| `exp_rules.py` | B6 | khoảng 70 phút | [so-lieu-b6.md](so-lieu-b6.md) |
| `exp_hybrid.py` | B7, cần cache TMDB | khoảng 45 phút | [so-lieu-b7.md](so-lieu-b7.md) |
| `exp_lightgcn.py` | B8 | 1,5-2 giờ | [so-lieu-b8.md](so-lieu-b8.md) |
| `exp_policy.py` | B9: chọn `N_IT`, fold-in | khoảng 10 phút | [so-lieu-serve.md](so-lieu-serve.md) |

Chạy bằng `.venv\Scripts\python scripts\<tên script>`, sau khi đã đặt `$env:PYTHONIOENCODING`.

## 8. Dọn dẹp và sự cố thường gặp

- Xóa user và đánh giá đã thử trên sản phẩm: tắt server, xóa `data/serve/danh_gia_moi.jsonl`, chạy lại.
- Bỏ cache, huấn luyện lại: thêm `--rebuild` cho `recsys.web` hoặc `recsys.serve`.
- Cổng 5000 hoặc 8000 đang bận: thêm `--port 5001` hoặc cổng khác.
- Chữ tiếng Việt trong terminal bị lỗi: chạy `$env:PYTHONIOENCODING = "utf-8"` rồi chạy lại lệnh.
- PowerShell báo `The term 'PYTHONIOENCODING=utf-8' is not recognized`: lệnh đó viết cho Bash, ví dụ chép từ README. Đặt biến như ở đầu tài liệu rồi bỏ tiền tố `PYTHONIOENCODING=utf-8`.
- Ảnh bìa không hiện: kiểm tra mạng và cache TMDB, hoặc chạy với `--no-posters`.
- Web demo lần đầu chạy rất lâu: đó là bước huấn luyện 9 mô hình, khoảng 16 phút. Dùng `--models` để nạp ít mô hình hơn.
