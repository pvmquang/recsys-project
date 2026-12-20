# Checklist sửa repo và slide

Gộp từ hai nguồn, mỗi việc chỉ ghi một lần:

- **FB**: file feedback của thành viên nhóm, 27/10/2026. Đọc code và slide, chưa chạy lại số.
- **RV**: review ngày 28/10/2026, có chạy lại trên ml-latest-small, seed 42, k=40.

Mọi con số trong file này đều đã được đo lại; chỗ nào chưa kiểm được thì ghi rõ.
Mục slide lấy từ FB vì RV chưa xem được slide.

**Cách dùng:** điền tên vào `@...`, xong thì đánh `[x]` và ghi mã mục (ví dụ `1.3`)
vào commit message. Mục có 🗳️ phải cả nhóm đồng ý trước khi làm, vì đổi số của mọi bậc.

---

## Đợt 1 — Trước buổi trình bày

Các mục này đổi số liệu trên slide. Làm 1.1–1.6 xong mới chạy lại (1.8).

### Repo

- [x] **1.1 Sửa seed của `RandomRec`** · @... · *FB#3a + RV*
  - `default_rng(self.seed + user_id)` làm các seed chồng nhau: user `u` ở seed 1 dùng
    đúng luồng của user `u+1` ở seed 0. Seed 0–5 cho recall@10 = 0.1115 ở 5/6 lần.
  - Với 10 seed độc lập: AUC trung bình **0.4965** (0.479–0.509), recall@10 **0.093**,
    khớp lý thuyết. Vậy AUC 0.5258 là một lần rút xui, **khung đo không sai**.
  - Sửa: `np.random.default_rng([self.seed, int(user_id)])`.

- [x] **1.2 `recommend()` bỏ item điểm `-inf`** · @... · *RV*
  - Một user không có láng giềng UserKNN nhận 20 phim tùy ý, và chúng được đếm vào
    coverage. Sau này sẽ hiện lên giao diện Flask.
  - Đổi hành vi, không đổi giao diện hợp đồng ở `base.py`. Làm trước khi B3 bắt đầu.

- [x] **1.3 Coverage tính cho từng k, bảng chính dùng coverage@10** · @... · *FB#2*
  - Hiện là coverage@20 (`recommend(k=max(ks))`) nhưng đặt cạnh các cột @10.
  - Số @10 hiện tại: Popularity 0.0125 · ItemKNN 0.0768 · UserKNN 0.0298.
    ItemKNN vẫn phủ gấp ~6 lần Popularity.

- [x] **1.4 Bootstrap CI theo user trong runner** · @... · *FB#7 + RV*
  - Số đo hiện tại (95% CI, 610 user):

    | chênh lệch | giá trị | CI | kết luận |
    |---|---|---|---|
    | AUC UserKNN − Popularity | +0.0093 | [−0.0056, +0.0244] | nhiễu |
    | AUC Popularity − ItemKNN | +0.0114 | [−0.0081, +0.0311] | nhiễu |
    | nDCG@10 ItemKNN − UserKNN | +0.0506 | [+0.0293, +0.0716] | **đứng được** |

  - k=40 so với k=80 chênh 0.0008 nDCG — gần như chắc chắn là nhiễu.

- [x] **1.5 Nhóm user chia theo phân vị** · @... · *FB#1 + RV*
  - Nhóm "5–20" thực chất là **29 user có 19–20 tương tác** (mọi user ml-latest-small
    có ≥ 20 rating). Chênh nDCG UserKNN − ItemKNN trong nhóm: +0.028, CI [−0.090, +0.159].
  - Chia 3 nhóm bằng nhau theo số tương tác. Sửa luôn `ks[1]` gán cứng trong
    `_by_activity` (`runner.py`).

- [x] **1.6 `exp_knn.py` lưu CSV cho cả 3 thí nghiệm** · @... · *RV*
  - Hiện chỉ thí nghiệm 3 được ghi file; số thí nghiệm 1–2 trong README là chép tay.

- [x] **1.7 Lỗi chữ** · @... · *FB#8, #10, #11*
  - "tám bậc B0–B8" → "chín bậc": `README.md:47` và docstring `recsys/base.py:3`.
  - Docstring `exp_knn.py`: "Hai thi nghiem" → "Ba thi nghiem".
  - README thêm `source .venv/bin/activate` cho macOS/Linux.

- [x] **1.8 Chạy lại `run_eval.py` + `exp_knn.py`, cập nhật bảng trong README** · @...
  - Sau khi xong 1.1–1.6. Số mới là số dùng cho slide.

- [x] **1.9 `explain()` hiện tên phim** · @... · *FB#9 + RV*
  - Đang in mã phim ("gan nhat: 318, 296"). Cần cho slide 10.
  - Truyền dict `titles` tùy chọn khi tạo mô hình; **không** gọi `load_movies()` bên trong
    mô hình (mô hình sẽ phụ thuộc file/mạng, test chậm).

### Slide

Số liệu mới và gợi ý câu chữ cho từng slide: [so-lieu-slide.md](so-lieu-slide.md).

- [ ] **S1 Điền chỗ trống** · @... · *FB#4*
  - Slide 1: tên nhóm, giảng viên hướng dẫn. Slide 2: họ tên, MSSV, email.

- [x] **S2 Slide 4 và 8: "không nhìn thấy tương lai"** · @... · *FB#3b + RV*
  - Đổi thành "không nhìn thấy tương lai **của chính người dùng đó**".
  - Lý do: train vẫn chứa tương tác về sau của user khác (ví dụ số đếm của Popularity).
  - Kết quả: slide 8 thêm validation, "dự đoán tương tác" (16,2% dưới 3 sao) và hạn chế rò
    rỉ giữa các user. Bỏ câu "phim test do mã phim quyết định" vì 2.3 đã phá hòa.

- [x] **S3 Slide 7: viết lại** · @... · *FB#1*
  - Bỏ kết luận về "user ít lịch sử" — nhóm đó là 19–20 tương tác, 29 user, chênh lệch là nhiễu.
  - Không dùng bảng này làm căn cứ cho B7, hay cho kịch bản "Người dùng mới" ở slide 5.
  - Dùng số mới từ 1.5, hoặc ghi "cold-start sẽ đo ở 2.8".
  - Kết quả: số theo giao thức đợt 2 (k = 80/40), +0.057, +0.063, +0.045 nDCG@10. Cold-start
    thật thành slide 13 mới, số từ 2.8, B3, B4, B7, B8.

- [x] **S4 Slide 10: thay [Phim A], [Phim B]** · @... · *FB#4, #9*
  - Dùng output thật của `explain()` sau 1.9.
  - Kết quả: User 1 → Aliens, số theo giao thức đợt 2 (48 phim tương tự, 19 người).

- [x] **S5 Slide 11: bảng kết quả** · @... · *FB#2, #3a + RV*
  - Cột coverage ghi rõ @10, dùng số từ 1.8.
  - "Khung đo tính đúng" → "kiểm tra bằng Random không phát hiện lỗi".
  - Random báo trung bình nhiều seed (sau 1.1).
  - Bỏ các câu "UserKNN thắng AUC", "Popularity AUC cao hơn ItemKNN" (xem 1.4).
  - Kết quả: bảng B0-B8 lấy từ README, ghi giao thức lấy mẫu dưới bảng. Thêm slide 12 cho
    toàn danh mục (2.4). File: "Hệ gợi ý phim lai ghép - cập nhật B0-B8.pptx", nằm ngoài repo.

---

## Đợt 2 — Trước khi bắt đầu B3

Đổi giao thức chung, nên **mọi số B0–B2 sẽ thay đổi**. Thống nhất xong thì làm
một lần, rồi chạy lại toàn bộ.

- [x] 🗳️ **2.1 Tách tập validation** · @... · *FB#6*
  - `exp_knn.py` đang chọn k ngay trên test. Từ B3 có nhiều siêu tham số hơn.
  - Đề xuất: validation = tương tác áp chót mỗi user. Chọn siêu tham số trên
    validation, rồi huấn luyện lại trên train + validation và đo trên test.
  - Nhóm chốt: theo đề xuất. Kết quả: `split.validation()`. Validation chọn ItemKNN k = 80,
    UserKNN k = 40, ghi ở `knn.K_ITEM`, `knn.K_USER`. Mọi script lấy k từ đó.

- [x] 🗳️ **2.2 Item test có rating thấp** · @... · *RV*
  - 15.4% item test được chấm < 3 sao (11.8% ≤ 2). Mô hình đang được thưởng khi
    gợi ý trúng phim user không thích.
  - Chọn một: chỉ lấy item test ≥ 3.5 sao, hoặc giữ nguyên và ghi rõ bài toán là
    "dự đoán tương tác", không phải "dự đoán sở thích".
  - Nhóm chốt: giữ nguyên, gọi đúng tên bài toán là "dự đoán tương tác". Ghi ở docstring
    `split.py`, README và mục hạn chế của `so_lieu_slide.py`. Sau khi phá hòa (2.3): 16,2%
    item test dưới 3 sao, 12,6% từ 2 sao trở xuống.

- [x] 🗳️ **2.3 Phá hòa timestamp** · @... · *FB#3b + RV*
  - 94/610 user (15%) có nhiều phim trùng timestamp cuối, nhiều nhất 34 phim cùng
    một giây. Item test khi đó do `item_id` lớn nhất quyết định — thiên về phim mới.
  - Phá hòa ngẫu nhiên theo seed, hoặc ghi rõ thành hạn chế.
  - Nhóm chốt: phá hòa ngẫu nhiên. Kết quả: `split.sort_with_random_ties`, luồng ngẫu nhiên
    riêng nên item âm không đổi. Phim test đổi ở 59/94 user bị trùng.

- [x] **2.4 Đánh giá thêm trên toàn danh mục** · @... · *FB#5 + RV*
  - Trung vị độ phổ biến: item đúng 39 lượt, item âm 3 lượt → lấy mẫu đều có lợi cho
    Popularity. Xem Krichene & Rendle, KDD 2020.
  - 610 user × 9.724 phim vẫn chạy nhanh. Bảng cuối kỳ có thêm một bảng này.
  - Kết quả: `evaluate(..., full_catalog=True)`, `run_eval.py --full-catalog`. Chênh nDCG@10
    co lại khoảng 8 lần; chỉ ItemKNN − Popularity còn có ý nghĩa (+0.014, cận dưới +0.003).
    24-38/610 user trúng top-10. Xem [so-lieu-dot-2.md](so-lieu-dot-2.md).

- [x] **2.5 AUC xử lý thế hòa + báo tỉ lệ ứng viên `-inf`** · @... · *RV*
  - Ứng viên điểm `-inf`: ItemKNN 87.9%, UserKNN 71.9%, Popularity 0.3%.
    AUC của KNN chủ yếu đo "item đúng có láng giềng không".
  - Tính AUC từ điểm, cặp bằng nhau tính 0.5.
  - Kết quả: `metrics.auc_from_scores`, cột `vo_cuc` trong runner. Sau 2.1-2.3, cả ba cặp
    so sánh AUC là nhiễu. AUC phụ thuộc tỉ lệ phim đúng bị `-inf` (ItemKNN 23%, UserKNN
    18,7%) nhiều hơn chất lượng xếp hạng.

- [x] **2.6 Ghi vào báo cáo: 23/610 item test không có trong train** · @... · *RV*
  - Không mô hình lọc cộng tác nào đoán được → recall có trần ~96%.
  - Đã đo ở `scripts/exp_content.py` (mục 2): B0, B1, B4 trúng top-10 cho 0/23 user, B5 trúng
    5/23 khi lấy mẫu, 1/23 trên toàn danh mục. Còn việc viết vào báo cáo.
  - Kết quả: `docs/bao-cao/main.tex` mục 2.4 (trần ~96%) và mục 5.7 (B0-B4 0/23, B5 5/23 và 1/23,
    B7 7/23 và 2/23).

- [x] **2.7 Ghi vào báo cáo: rò rỉ giữa các user** · @... · *FB#3b + RV*
  - Leave-one-out theo từng user vẫn để train chứa tương lai của user khác
    (Ji et al., 2020). Phương án mạnh hơn: cắt theo một mốc thời gian chung.
  - Kết quả: `docs/bao-cao/main.tex` mục 4.1 và hạn chế (ii) ở mục 7.2, trích Ji et al. (ACM TOIS
    2023, bản tạp chí của bài 2020).

- [x] **2.8 Đo cold-start thật** · @... · *FB#1*
  - Cắt lịch sử train của một phần user xuống 1, 3, 5 tương tác rồi đo lại.
    Đây mới là căn cứ cho B7.
  - Kết quả: `split.truncate_history`, `scripts/exp_giao_thuc.py`. Popularity tốt nhất ở 1
    tương tác; UserKNN hơn ItemKNN có ý nghĩa ở 3 và 5, hòa ở 10; ItemKNN tốt nhất ở lịch
    sử đầy đủ.

---

## Đợt 3 — Khi rảnh

- [x] **3.1 Khử trùng `tmdb_id`** · @... · *RV*
  - `links.csv` có 1 `tmdb_id` trùng → `build_cache` tải 2 lần → `load_metadata`
    nhân đôi dòng. Khử trùng `todo` và `drop_duplicates("tmdb_id")` trong `load_cache`.
- [x] **3.2 CI GitHub Actions chạy `pytest`** · @... · *RV*
- [x] **3.3 `pyproject.toml` + `pip install -e .`**, bỏ `sys.path.insert` trong script · @... · *RV*
- [x] **3.4 README hướng dẫn cài bằng `requirements-lock.txt`** để 3 máy cùng phiên bản · @... · *RV*
- [x] **3.5 Lưu kết quả kèm seed + git commit hash** · @... · *RV*

---

## Đợt 4 — Sản phẩm

- [x] **4.1 Gói `recsys/serve/`: gợi ý theo tình huống của từng user** · @...
  - Đầu ra của đồ án là sản phẩm gợi ý cho từng người dùng, không chỉ bảng so sánh mô hình.
  - Kết quả: `Policy` (B9) chọn Popularity, BPR hay B7 theo số phim đã chấm, `N_IT = 10` chọn
    trên validation (`scripts/exp_policy.py`). Ở 1 tương tác B9 hơn B7 +0.010 nDCG@10, có ý nghĩa.
    `Policy.fold_in()` phục vụ user mới, ngang vector đã huấn luyện (0.5250 so với 0.5215, nhiễu).
    `Engine` huấn luyện trên toàn bộ dữ liệu, ghi log đánh giá mới; `python -m recsys.serve` chạy
    API JSON và trang web. Số liệu: [so-lieu-serve.md](so-lieu-serve.md).
- [ ] **4.2 Cả nhóm thống nhất trọng tâm sản phẩm trong báo cáo và slide** · @...
  - Slide hiện trình bày so sánh B0-B8. Cần thêm phần sản phẩm: ba tình huống, fold-in, API.
  - Ngày 20/12/2026 đã chốt hướng: đồ án là xây hệ gợi ý phim demo, so sánh chỉ là căn cứ chọn
    kỹ thuật. Còn chờ cả nhóm đồng ý và làm 4.3-4.6.

## Đợt 5 — Chuyển trọng tâm sang hệ gợi ý demo

Yêu cầu đồ án là xây hệ gợi ý phim và các kỹ thuật dùng để xây nó, không phải so sánh kỹ thuật.
Không đổi số liệu nào, chỉ sắp xếp lại cách trình bày.

- [x] **4.3 README mở đầu bằng hệ gợi ý demo** · @...
  - Kết quả: README đi theo thứ tự chạy demo, sáu chức năng, kiến trúc, năm kỹ thuật trong hệ kèm
    căn cứ, bốn kỹ thuật không dùng, API, đánh giá. Các mục B1-B8 chuyển nguyên văn sang
    [so-sanh-ky-thuat.md](so-sanh-ky-thuat.md).
- [x] **4.4 Báo cáo `docs/bao-cao/main.tex` sắp lại chương theo hệ gợi ý** · @...
  - Thứ tự: bài toán, dữ liệu, kiến trúc hệ, các kỹ thuật trong hệ, sản phẩm, đánh giá rút gọn
    thành căn cứ chọn kỹ thuật, kết luận. UserKNN, ALS, luật kết hợp, LightGCN chỉ còn lý do không dùng.
  - Kết quả: 7 chương và phụ lục A. Ba câu hỏi nghiên cứu đổi thành ba câu hỏi thiết kế Q1-Q3. Thêm
    bảng năm kỹ thuật trong hệ, bảng giao diện, bảng bốn kỹ thuật không dùng. Mọi bảng số giữ nguyên
    văn. Chưa biên dịch thử vì máy chưa có LaTeX.
- [ ] **4.5 Slide trình bày hệ demo trước, bảng so sánh sau** · @...
  - Demo trực tiếp `python -m recsys.serve`: ba tình huống, chấm phim, phim tương tự.
- [x] **4.6 Thêm tính năng cho demo** · @...
  - Trang chi tiết phim `/phim/<id>`: ảnh bìa, đạo diễn, diễn viên, tóm tắt, phim tương tự.
  - Kết quả: `Engine.detail()` và route `/phim/<id>`, `GET /api/movies/<id>?user=` trong
    `recsys/serve/`, template `movie.html`. Khối "Với bạn" ghi điểm đã chấm hoặc nhánh và câu
    giải thích của Policy. Thêm 8 test, tổng 326 test qua. Phim 2571: 2 đạo diễn, 278 đánh giá,
    trung bình 4.19, phim tương tự đầu là Fight Club. Render được trang của cả 9742 phim, trung vị 0,9 ms.
