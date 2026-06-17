"""
main.py — Khởi chạy toàn bộ quy trình: Tiền xử lý, Huấn luyện và Đánh giá

Chạy bằng lệnh:
    python src/main.py
"""

import os
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from config import PROCESSED_PATH
from preprocessing import run_preprocessing
from modeling import (
    prepare_data, select_features_rf,
    train_random_forest, train_lightgbm, train_catboost,
    evaluate_model
)

def main():
    print("=" * 80)
    print(" BẮT ĐẦU QUY TRÌNH DỰ ĐOÁN RỦI RO TÍN DỤNG ".center(80, "*"))
    print("=" * 80)

    # 1. Tiền xử lý dữ liệu
    # Nếu chưa có file đã tiền xử lý thì chạy pipeline, nếu có rồi có thể skip hoặc chạy lại.
    # Trong môi trường thực tế, có thể check os.path.exists(PROCESSED_PATH)
    # Tuy nhiên ở đây chúng ta chạy lại toàn bộ để trình diễn.
    print("\n>>> BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU")
    try:
        # Nếu thư mục data chưa có file loan_data.csv gốc, nó sẽ lỗi. 
        # Chúng ta giả định user đã cấu hình đúng DATA_PATH.
        df_processed = run_preprocessing()
    except Exception as e:
        print(f"[Lỗi] Không thể chạy tiền xử lý: {e}")
        print(f"Đang thử đọc trực tiếp từ {PROCESSED_PATH} nếu tồn tại...")
        if os.path.exists(PROCESSED_PATH):
            df_processed = pd.read_csv(PROCESSED_PATH)
        else:
            print("Không tìm thấy dữ liệu. Vui lòng kiểm tra lại data path.")
            return

    # 2. Chuẩn bị dữ liệu (Split, Undersampling, Scaling)
    print("\n>>> BƯỚC 2: CHUẨN BỊ DỮ LIỆU (Split, Resampling, Scaling)")
    X_train_scaled, X_test_scaled, y_train, y_test = prepare_data(df_processed, use_undersampling=True)

    # 3. Lựa chọn đặc trưng (Feature Selection với Random Forest)
    print("\n>>> BƯỚC 3: LỰA CHỌN ĐẶC TRƯNG")
    X_train_filtered, X_test_filtered, selected_features = select_features_rf(
        X_train_scaled, y_train, X_test_scaled
    )

    # 4. Huấn luyện mô hình và Đánh giá
    print("\n>>> BƯỚC 4: HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH")
    
    # 4.1 Random Forest
    rf_model = train_random_forest(X_train_filtered, y_train)
    rf_pred_proba = rf_model.predict_proba(X_test_filtered)[:, 1]
    evaluate_model(y_test, rf_pred_proba, model_name="Random Forest")
    
    # 4.2 LightGBM
    lgbm_model = train_lightgbm(X_train_filtered, y_train)
    lgbm_pred_proba = lgbm_model.predict_proba(X_test_filtered)[:, 1]
    evaluate_model(y_test, lgbm_pred_proba, model_name="LightGBM")
    
    # 4.3 CatBoost
    catboost_model = train_catboost(X_train_filtered, y_train)
    catboost_pred_proba = catboost_model.predict_proba(X_test_filtered)[:, 1]
    evaluate_model(y_test, catboost_pred_proba, model_name="CatBoost")

    print("\n" + "=" * 80)
    print(" HOÀN THÀNH QUY TRÌNH ".center(80, "*"))
    print("=" * 80)

if __name__ == "__main__":
    main()
