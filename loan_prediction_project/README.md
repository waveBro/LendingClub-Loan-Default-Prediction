# Loan Status Prediction Project

Dự án này là kết quả tổ chức và chuẩn hoá mã nguồn từ 2 file Jupyter Notebook về phân tích và dự đoán rủi ro tín dụng (Fully Paid vs Charged Off). 
Cấu trúc code đã được refactor thành một dự án Python hoàn chỉnh, dễ maintain, dễ thay đổi cấu hình và sẵn sàng cho môi trường production.

## Cấu trúc thư mục

```text
loan_prediction_project/
├── data/                  # Nơi chứa data gốc và data sau xử lý
├── notebooks/             # (Tùy chọn) Nơi lưu giữ lại các notebook gốc nếu cần
├── src/                   # Mã nguồn chính
│   ├── config.py          # Toàn bộ cấu hình: đường dẫn, tham số, features...
│   ├── preprocessing.py   # Pipeline tiền xử lý và feature engineering
│   ├── modeling.py        # Định nghĩa các hàm huấn luyện, tính ngưỡng tối ưu, đánh giá
│   └── main.py            # File điều phối chạy từ end-to-end
└── requirements.txt       # Các thư viện cần thiết
```

## Các điểm nổi bật (Lấy phần tốt nhất từ 2 notebooks gốc)
1. **Tiền xử lý (Preprocessing):**
    - Loại bỏ Data Leakage.
    - Xử lý Outlier theo các ngưỡng cắt cực trị (`cap/clip` và `drop`).
    - Điền missing value thông minh (Ví dụ: bankruptcies theo group income).
    - Tạo các One-hot encoding với `drop_first=True` để tránh multicollinearity.

2. **Xử lý mất cân bằng dữ liệu:**
    - Sử dụng `RandomUnderSampler` từ `imbalanced-learn`.
    - Tính toán tự động `class_weight` / `scale_pos_weight` cho các models.

3. **Feature Selection:**
    - Train Random Forest sơ bộ để chọn ra top features có `importance > 0.01` (chỉ dùng các đặc trưng thực sự có ý nghĩa).

4. **Tối ưu hoá ngưỡng (Threshold Optimization):**
    - Tìm ngưỡng cân bằng chi phí (FP tốn kém hơn FN).
    - Tìm ngưỡng dựa trên F1-score kết hợp với ràng buộc `Recall (Fully Paid) > 0.7`.

5. **Các mô hình sử dụng:**
    - Random Forest
    - LightGBM
    - CatBoost

## Hướng dẫn chạy dự án

1. **Cài đặt thư viện:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Chuẩn bị dữ liệu:**
   Đảm bảo bạn có file dữ liệu gốc và cập nhật lại đường dẫn `DATA_PATH` trong file `src/config.py` cho khớp với máy của bạn. Mặc định đang set là `../data/loan_data.csv`.

3. **Khởi chạy quy trình:**
   Mở terminal tại thư mục gốc của project (nơi chứa thư mục `src`) và chạy:
   ```bash
   python src/main.py
   ```
   *Quá trình sẽ tự động đọc data gốc, làm sạch, lưu bản sao tiền xử lý, chia tập dữ liệu, chọn đặc trưng, huấn luyện các mô hình, tìm ngưỡng và in ra các đánh giá chi tiết trên màn hình (Classification Report, Cost, Confusion Matrix).*
