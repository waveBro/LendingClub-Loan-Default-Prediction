"""
modeling.py — Xây dựng mô hình dự đoán rủi ro tín dụng

Tổng hợp các mô hình và kỹ thuật từ 2 notebook:
1. Random Forest (từ DEMO2 & new_notebook)
2. LightGBM (từ new_notebook)
3. CatBoost (từ new_notebook)
4. Tối ưu hoá ngưỡng (Threshold Optimization)
    - Dựa trên hàm chi phí (Cost-based - DEMO2)
    - Dựa trên F1-score và G-mean kết hợp ràng buộc Recall > 0.7 (new_notebook)
5. Xử lý mất cân bằng dữ liệu (Undersampling, Class weights)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.under_sampling import RandomUnderSampler

from config import (
    TARGET_COL, RANDOM_STATE, TEST_SIZE,
    RF_FEATURE_SELECTION_PARAMS, RF_PARAMS, LGBM_PARAMS, CATBOOST_PARAMS,
    THRESHOLD_RANGE, MIN_RECALL_CLASS1, COST_FN, COST_FP,
    IMPORTANCE_THRESHOLD
)

# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA PREPARATION (Split, Scale, Resample)
# ══════════════════════════════════════════════════════════════════════════════

def prepare_data(df: pd.DataFrame, use_undersampling: bool = True):
    """
    Tách features, target, split train/test, scaling và xử lý mất cân bằng.
    """
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n[Split] Kích thước X_train: {X_train.shape}, X_test: {X_test.shape}")

    if use_undersampling:
        rus = RandomUnderSampler(random_state=RANDOM_STATE)
        X_train, y_train = rus.fit_resample(X_train, y_train)
        print(f"[Undersampling] Phân phối y_train sau undersampling:")
        print(y_train.value_counts())

    # Lưu lại column names trước khi scaling
    feature_names = X_train.columns.tolist()

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Chuyển lại thành DataFrame để giữ tên cột
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_names)

    return X_train_scaled, X_test_scaled, y_train, y_test

# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def select_features_rf(X_train, y_train, X_test):
    """
    Huấn luyện Random Forest sơ bộ để chọn đặc trưng quan trọng > 0.01 (từ new_notebook).
    """
    print("\n[Feature Selection] Đang chọn đặc trưng bằng Random Forest...")
    rf = RandomForestClassifier(**RF_FEATURE_SELECTION_PARAMS)
    rf.fit(X_train, y_train)
    
    importance_df = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    important_features = importance_df[importance_df['importance'] > IMPORTANCE_THRESHOLD]['feature'].tolist()
    print(f"  → Đã chọn {len(important_features)} đặc trưng (importance > {IMPORTANCE_THRESHOLD}).")
    
    return X_train[important_features], X_test[important_features], important_features

# ══════════════════════════════════════════════════════════════════════════════
# 3. MÔ HÌNH (Models)
# ══════════════════════════════════════════════════════════════════════════════

def train_random_forest(X_train, y_train):
    print("\n[Huấn luyện] Random Forest...")
    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X_train, y_train)
    return model

def train_lightgbm(X_train, y_train):
    print("[Huấn luyện] LightGBM...")
    # Tính scale_pos_weight = số lượng lớp 0 / số lượng lớp 1
    scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
    params = LGBM_PARAMS.copy()
    params['scale_pos_weight'] = scale_pos_weight
    
    model = LGBMClassifier(**params)
    model.fit(X_train, y_train)
    return model

def train_catboost(X_train, y_train):
    print("[Huấn luyện] CatBoost...")
    model = CatBoostClassifier(**CATBOOST_PARAMS)
    model.fit(X_train, y_train)
    return model

# ══════════════════════════════════════════════════════════════════════════════
# 4. TỐI ƯU NGƯỠNG (Threshold Optimization)
# ══════════════════════════════════════════════════════════════════════════════

def calculate_cost(y_test, y_pred, cost_fn=COST_FN, cost_fp=COST_FP):
    """
    Tính chi phí dựa trên ma trận nhầm lẫn (Từ DEMO2)
    FP (dự đoán Fully Paid nhưng thực tế Charged Off) tốn kém hơn nhiều so với
    FN (dự đoán Charged Off nhưng thực tế Fully Paid).
    """
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return (fn * cost_fn) + (fp * cost_fp)

def find_optimal_threshold_cost_based(y_pred_proba, y_test):
    """
    Tìm ngưỡng dựa trên hàm chi phí thấp nhất (Từ DEMO2).
    """
    thresholds = np.arange(*THRESHOLD_RANGE)
    costs = []
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        costs.append(calculate_cost(y_test, y_pred))
        
    optimal_idx = np.argmin(costs)
    return thresholds[optimal_idx], costs[optimal_idx]

def find_optimal_threshold_f1_recall(y_pred_proba, y_test):
    """
    Tìm ngưỡng dựa trên F1-score với ràng buộc Recall lớp 1 > MIN_RECALL_CLASS1 (Từ new_notebook).
    """
    thresholds = np.arange(*THRESHOLD_RANGE)
    f1_scores = []
    recall_1_scores = []
    
    for threshold in thresholds:
        y_pred_adjusted = (y_pred_proba >= threshold).astype(int)
        f1_scores.append(f1_score(y_test, y_pred_adjusted, average='weighted'))
        recall_1_scores.append(recall_score(y_test, y_pred_adjusted, pos_label=1))
        
    f1_scores = np.array(f1_scores)
    recall_1_scores = np.array(recall_1_scores)
    
    valid_indices = np.where(recall_1_scores > MIN_RECALL_CLASS1)[0]
    
    if len(valid_indices) > 0:
        valid_thresholds = thresholds[valid_indices]
        valid_f1_scores = f1_scores[valid_indices]
        optimal_idx = np.argmax(valid_f1_scores)
        return valid_thresholds[optimal_idx]
    else:
        return 0.5 # Default

# ══════════════════════════════════════════════════════════════════════════════
# 5. ĐÁNH GIÁ (Evaluation)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(y_test, y_pred_proba, model_name="Model"):
    print(f"\n{'='*50}")
    print(f"ĐÁNH GIÁ MÔ HÌNH: {model_name}")
    print(f"{'='*50}")
    
    # Đánh giá với ngưỡng mặc định 0.5
    print("\n--- Ngưỡng mặc định (0.5) ---")
    y_pred_default = (y_pred_proba >= 0.5).astype(int)
    print(classification_report(y_test, y_pred_default, target_names=['Charged Off', 'Fully Paid']))
    
    # Tìm ngưỡng tối ưu (Cost-based)
    opt_thresh_cost, min_cost = find_optimal_threshold_cost_based(y_pred_proba, y_test)
    y_pred_cost = (y_pred_proba >= opt_thresh_cost).astype(int)
    print(f"\n--- Ngưỡng tối ưu theo Chi phí ({opt_thresh_cost:.2f}) ---")
    print(f"Chi phí thấp nhất: {min_cost:.2f}")
    print(f"Accuracy : {accuracy_score(y_test, y_pred_cost):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_cost):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred_cost):.4f}")
    
    # Tìm ngưỡng tối ưu (F1 & Recall > 0.7)
    opt_thresh_f1 = find_optimal_threshold_f1_recall(y_pred_proba, y_test)
    y_pred_f1 = (y_pred_proba >= opt_thresh_f1).astype(int)
    print(f"\n--- Ngưỡng tối ưu theo F1 & Recall ({opt_thresh_f1:.2f}) ---")
    print(classification_report(y_test, y_pred_f1, target_names=['Charged Off', 'Fully Paid']))
    
    # Vẽ Confusion Matrix cho ngưỡng F1
    cm = confusion_matrix(y_test, y_pred_f1)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Pred: Charged Off', 'Pred: Fully Paid'],
                yticklabels=['Actual: Charged Off', 'Actual: Fully Paid'])
    plt.title(f'{model_name} Confusion Matrix (Thresh={opt_thresh_f1:.2f})')
    plt.tight_layout()
    # plt.show() # Uncomment để hiển thị

    return opt_thresh_f1
