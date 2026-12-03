# Số liệu B9: chọn mô hình theo tình huống (sản phẩm)

Gói `recsys/serve/` là sản phẩm gợi ý. `Policy` (gọi là B9) chọn mô hình theo số phim user đã
chấm: 0 phim dùng Popularity, 1 đến `N_IT` phim dùng BPR thuần, nhiều hơn dùng B7. Ba mô hình
lấy từ một lần fit B7, nên B9 không huấn luyện thêm gì. `Policy.fold_in()` phục vụ user chưa có
lúc huấn luyện: giữ phần đã học của phim, chỉ tính phần riêng của user.

Căn cứ cho ba làn đã có từ B7 (docs/so-lieu-b7.md, mục 5): B7 kém BPR ở 1 tương tác, và phần
kém đó đến từ nhánh phim mới, không từ α. Script ở đây chọn ngưỡng trên validation và đo B9
bằng chính khung đo của B0-B8.

## Kết luận

### N_IT = 10, chọn trên validation, khớp hằng số trong `policy.py`

- Trung bình nDCG@10 của 5 kịch bản (cắt còn 1, 3, 5, 10 tương tác và lịch sử đầy đủ): B7 nguyên
  bản 0.4816, BPR cho mọi user 0.4831, N_IT = 10 được 0.4880.
- N_IT = 10, 20, 50 chênh nhau dưới 0.0003. Có ngưỡng quan trọng hơn giá trị chính xác của nó.
- User validation lịch sử đầy đủ có ít nhất 18 tương tác, nên mọi N_IT từ 10 đến 17 cho cùng kết
  quả. Chưa có CI trên validation.

### Trên bảng chính, B9 trùng B7 từng con số

- Cả 610 user test có hơn 10 tương tác trong train, nên đều rơi vào làn B7. nDCG@10 lấy mẫu
  0.5215, toàn danh mục 0.0375, giống hệt B7.
- B9 hơn BPR +0.033 nDCG@10 khi lấy mẫu, có ý nghĩa. Trên toàn danh mục chênh +0.001, là nhiễu.

### Ở user ít lịch sử, B9 bằng BPR và hơn B7 ở 1 tương tác

| lịch sử | Popularity | BPR | B7 | B9 | B9 − B7 |
|---|---|---|---|---|---|
| 0 | 0.361 | 0.044 | 0.361 | 0.361 | 0, cùng mô hình |
| 1 | 0.361 | 0.437 | 0.426 | 0.437 | +0.010 [+0.002, +0.018], có ý nghĩa |
| 3 | 0.361 | 0.466 | 0.456 | 0.466 | +0.009 [−0.000, +0.018], nhiễu |
| 5 | 0.360 | 0.491 | 0.487 | 0.491 | +0.004, nhiễu |
| 10 | 0.361 | 0.504 | 0.498 | 0.504 | +0.006, nhiễu |
| đầy đủ | 0.359 | 0.489 | 0.522 | 0.522 | 0, cùng mô hình |

nDCG@10, lấy mẫu, đủ 610 user, trên test. Ở mọi mức lịch sử, B9 bằng hoặc hòa mô hình tốt nhất.
Phần hơn B7 chỉ có ý nghĩa ở 1 tương tác.

### Fold-in không kém vector đã huấn luyện

- **Đối chứng công bằng, lịch sử đầy đủ:** fold-in trên chính mô hình đã học user đó được 0.5250,
  vector đã huấn luyện được 0.5215. Chênh +0.0035, CI [−0.006, +0.012], nhiễu.
- **User bị xóa hẳn khỏi train rồi fold-in 1 và 3 tương tác:** hơn huấn luyện lại với 1 và 3 tương
  tác đó trong train, +0.021 và +0.030, có ý nghĩa. Ở 5 và 10 tương tác chênh lệch là nhiễu.
  Chưa rõ nguyên nhân, chưa kiểm.
- Hàng "đầy đủ" của bảng fold-in đầu tiên ở mục 4 cho −0.032, có ý nghĩa. Hàng đó không so được:
  mô hình dùng cho fold-in thiếu 1/4 số user, tức khoảng 25% dữ liệu. Đối chứng công bằng ở trên
  thay thế nó.

### Giá phải trả

- Một lần fold-in: trung vị 8 ms ở 1 tương tác, 15 ms ở 10 tương tác, 46 ms ở lịch sử đầy đủ.
- Fit B7 trên toàn bộ 100.836 đánh giá mất khoảng 20 giây (`Engine.build`), thêm ItemKNN cho phim
  tương tự.
- Cả script `exp_policy.py` chạy khoảng 10 phút.

---

## Số liệu chi tiết

Output nguyên văn của `scripts/exp_policy.py`, tiêu đề hạ một cấp.

ml-latest-small · seed 42 · 610 user kiểm tra · B7 và các thành phần theo hằng số trong recsys/models/


### 1. Chọn n_it trên validation (nDCG@10)

Cắt lịch sử của từng 1/4 số user validation xuống n tương tác gần nhất, đo trên chính 1/4 đó. Cột cuối là trung bình 5 kịch bản. n_it = 0 là B7 nguyên bản, n_it = ∞ là BPR cho mọi user có lịch sử.

| n_it | 1 tương tác | 3 tương tác | 5 tương tác | 10 tương tác | đầy đủ | trung bình |
|---|---|---|---|---|---|---|
| 0 | 0.4102 | 0.4668 | 0.5028 | 0.5112 | 0.5173 | 0.4816 |
| 1 | 0.4166 | 0.4668 | 0.5028 | 0.5112 | 0.5173 | 0.4829 |
| 3 | 0.4166 | 0.4812 | 0.5028 | 0.5112 | 0.5173 | 0.4858 |
| 5 | 0.4166 | 0.4812 | 0.5113 | 0.5112 | 0.5173 | 0.4875 |
| **10** | 0.4166 | 0.4812 | 0.5113 | 0.5138 | 0.5173 | **0.4880** |
| 20 | 0.4166 | 0.4812 | 0.5113 | 0.5138 | 0.5164 | 0.4879 |
| 50 | 0.4166 | 0.4812 | 0.5113 | 0.5138 | 0.5160 | 0.4878 |
| ∞ | 0.4166 | 0.4812 | 0.5113 | 0.5138 | 0.4928 | 0.4831 |

Chọn n_it = 10. User validation lịch sử đầy đủ có ít nhất 18 tương tác, nên mọi n_it từ 10 đến 17 cho cùng kết quả.

### 2. Bảng chính trên test, lịch sử đầy đủ

Tình huống của 610 user test theo lịch sử trong train: du 610.

| Mô hình | giao thức | recall@10 | nDCG@10 | AUC | coverage@10 |
|---|---|---|---|---|---|
| B0-Popularity | lấy mẫu | 0.5967 [0.5573, 0.6361] | 0.3590 [0.3302, 0.3879] | 0.8315 | 0.0126 |
| B4-BPR | lấy mẫu | 0.7328 [0.6984, 0.7672] | 0.4886 [0.4590, 0.5176] | 0.8858 | 0.0911 |
| B7-Hybrid | lấy mẫu | 0.7656 [0.7311, 0.7984] | 0.5215 [0.4910, 0.5490] | 0.9170 | 0.0983 |
| B9-Policy | lấy mẫu | 0.7656 [0.7311, 0.7984] | 0.5215 [0.4910, 0.5490] | 0.9170 | 0.0983 |
| B0-Popularity | toàn danh mục | 0.0393 [0.0246, 0.0557] | 0.0182 [0.0109, 0.0264] | 0.8333 | 0.0126 |
| B4-BPR | toàn danh mục | 0.0705 [0.0508, 0.0918] | 0.0363 [0.0252, 0.0481] | 0.8870 | 0.0911 |
| B7-Hybrid | toàn danh mục | 0.0836 [0.0623, 0.1066] | 0.0375 [0.0272, 0.0487] | 0.9173 | 0.0983 |
| B9-Policy | toàn danh mục | 0.0836 [0.0623, 0.1066] | 0.0375 [0.0272, 0.0487] | 0.9173 | 0.0983 |

| B9 trừ | nDCG@10, lấy mẫu | nDCG@10, toàn danh mục |
|---|---|---|
| B7-Hybrid | +0.0000 [+0.0000, +0.0000] nhiễu | +0.0000 [+0.0000, +0.0000] nhiễu |
| B4-BPR | +0.0328 [+0.0175, +0.0474] **có ý nghĩa** | +0.0012 [-0.0098, +0.0118] nhiễu |
| B0-Popularity | +0.1625 [+0.1379, +0.1876] **có ý nghĩa** | +0.0193 [+0.0071, +0.0314] **có ý nghĩa** |

### 3. User mới: cắt còn n tương tác gần nhất

nDCG@10, lấy mẫu, đủ 610 user, CI 95%. n_it = 10.

| giữ lại | B0-Popularity | B4-BPR | B7-Hybrid | B9-Policy | B9 − B7 | B9 − BPR | B9 − Popularity |
|---|---|---|---|---|---|---|---|
| 0 tương tác | 0.3610 [0.3325, 0.3890] | 0.0442 [0.0328, 0.0569] | 0.3610 [0.3325, 0.3890] | 0.3610 [0.3325, 0.3890] | +0.0000 [+0.0000, +0.0000] nhiễu | +0.3168 [+0.2860, +0.3476] **có ý nghĩa** | +0.0000 [+0.0000, +0.0000] nhiễu |
| 1 tương tác | 0.3610 [0.3326, 0.3891] | 0.4367 [0.4082, 0.4662] | 0.4264 [0.3978, 0.4560] | 0.4367 [0.4082, 0.4662] | +0.0103 [+0.0023, +0.0182] **có ý nghĩa** | +0.0000 [+0.0000, +0.0000] nhiễu | +0.0756 [+0.0510, +0.1011] **có ý nghĩa** |
| 3 tương tác | 0.3613 [0.3328, 0.3894] | 0.4656 [0.4359, 0.4946] | 0.4564 [0.4272, 0.4853] | 0.4656 [0.4359, 0.4946] | +0.0092 [-0.0004, +0.0183] nhiễu | +0.0000 [+0.0000, +0.0000] nhiễu | +0.1043 [+0.0772, +0.1303] **có ý nghĩa** |
| 5 tương tác | 0.3600 [0.3315, 0.3883] | 0.4908 [0.4609, 0.5211] | 0.4865 [0.4569, 0.5164] | 0.4908 [0.4609, 0.5211] | +0.0043 [-0.0048, +0.0138] nhiễu | +0.0000 [+0.0000, +0.0000] nhiễu | +0.1308 [+0.1037, +0.1596] **có ý nghĩa** |
| 10 tương tác | 0.3612 [0.3320, 0.3891] | 0.5035 [0.4743, 0.5330] | 0.4979 [0.4682, 0.5272] | 0.5035 [0.4743, 0.5330] | +0.0056 [-0.0044, +0.0160] nhiễu | +0.0000 [+0.0000, +0.0000] nhiễu | +0.1423 [+0.1170, +0.1690] **có ý nghĩa** |
| đầy đủ | 0.3590 [0.3302, 0.3879] | 0.4886 [0.4590, 0.5176] | 0.5215 [0.4910, 0.5490] | 0.5215 [0.4910, 0.5490] | +0.0000 [+0.0000, +0.0000] nhiễu | +0.0328 [+0.0175, +0.0474] **có ý nghĩa** | +0.1625 [+0.1379, +0.1876] **có ý nghĩa** |

### 4. Fold-in so với huấn luyện lại

Mô hình fit trên train đã xóa hẳn 1/4 số user (lần fit 0 tương tác của mục 3), rồi fold-in n tương tác gần nhất của họ. "Huấn luyện lại" là B9 khi n tương tác đó nằm trong train lúc fit (mục 3, và mục 2 cho lịch sử đầy đủ). nDCG@10, lấy mẫu.

| lịch sử | huấn luyện lại | fold-in | fold-in − huấn luyện lại | thời gian fold-in, trung vị | p95 |
|---|---|---|---|---|---|
| 1 tương tác | 0.4367 [0.4082, 0.4662] | 0.4574 [0.4274, 0.4874] | +0.0207 [+0.0015, +0.0390] **có ý nghĩa** | 8 ms | 9 ms |
| 3 tương tác | 0.4656 [0.4359, 0.4946] | 0.4960 [0.4661, 0.5265] | +0.0304 [+0.0122, +0.0486] **có ý nghĩa** | 9 ms | 10 ms |
| 5 tương tác | 0.4908 [0.4609, 0.5211] | 0.5070 [0.4769, 0.5374] | +0.0162 [-0.0010, +0.0332] nhiễu | 11 ms | 12 ms |
| 10 tương tác | 0.5035 [0.4743, 0.5330] | 0.5103 [0.4811, 0.5414] | +0.0068 [-0.0103, +0.0233] nhiễu | 15 ms | 16 ms |
| đầy đủ | 0.5215 [0.4922, 0.5503] | 0.4892 [0.4612, 0.5162] | -0.0322 [-0.0488, -0.0171] **có ý nghĩa** | 46 ms | 76 ms |

Hàng "đầy đủ" ở trên trộn hai hiệu ứng: mô hình dùng cho fold-in fit trên train đã xóa 1/4 số user, tức thiếu khoảng 25% dữ liệu. Đối chứng công bằng: fold-in lịch sử đầy đủ trên CHÍNH mô hình đã học user đó (mục 2), đủ 610 user:

| | vector đã huấn luyện | fold-in | fold-in − đã huấn luyện |
|---|---|---|---|
| B9, lịch sử đầy đủ | 0.5215 [0.4910, 0.5490] | 0.5250 [0.4953, 0.5525] | +0.0035 [-0.0057, +0.0119] nhiễu |

### 5. Ví dụ gợi ý thật, mỗi tình huống một ví dụ

**User 1, 0 tương tác, tình huống `moi`**

- Forrest Gump (1994) (nhánh `pho_bien`): "Ban chua co lich su xem. Phim pho bien -- 328 nguoi da danh gia"
- Shawshank Redemption, The (1994) (nhánh `pho_bien`): "Ban chua co lich su xem. Phim pho bien -- 315 nguoi da danh gia"
- Pulp Fiction (1994) (nhánh `pho_bien`): "Ban chua co lich su xem. Phim pho bien -- 305 nguoi da danh gia"

**User 1, 3 tương tác, tình huống `it`**

- Jurassic Park (1993) (nhánh `bpr`): "Giong cac phim ban da xem: Back to the Future Part III (1990), Tombstone (1993), ¡Three Amigos! (1986)"
- Forrest Gump (1994) (nhánh `bpr`): "Giong cac phim ban da xem: Back to the Future Part III (1990), Tombstone (1993), ¡Three Amigos! (1986)"
- Independence Day (a.k.a. ID4) (1996) (nhánh `bpr`): "Giong cac phim ban da xem: Back to the Future Part III (1990), Tombstone (1993), ¡Three Amigos! (1986)"

**User 1, đủ 231 tương tác, tình huống `du`**

- Back to the Future Part II (1989) (nhánh `tron`): "Giong cac phim ban da xem: Back to the Future Part III (1990), Indiana Jones and the Temple of Doom (1984), Back to the Future (1985)"
- True Lies (1994) (nhánh `tron`): "Giong cac phim ban da xem: Batman (1989), Braveheart (1995), Stargate (1994)"
- Aliens (1986) (nhánh `tron`): "Giong cac phim ban da xem: Alien (1979), Terminator, The (1984), Star Wars: Episode V - The Empire Strikes Back (1980)"
