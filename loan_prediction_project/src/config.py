"""
config.py — Cấu hình toàn bộ project dự đoán rủi ro tín dụng
(Loan Status Prediction: Fully Paid vs Charged Off)
"""

# ─── Đường dẫn dữ liệu ────────────────────────────────────────────────────────
DATA_PATH = "../data/loan_data.csv"          # File dữ liệu gốc
PROCESSED_PATH = "../data/After_pre.csv"     # Sau khi tiền xử lý

# ─── Cột mục tiêu ─────────────────────────────────────────────────────────────
TARGET_COL = "loan_status"
TARGET_MAP = {"Fully Paid": 1, "Charged Off": 0}   # 1 = trả đủ, 0 = vỡ nợ

# ─── Danh sách feature ban đầu (loại bỏ data leakage + missing > 50%) ─────────
# Từ DEMO2: phân tích kỹ từng nhóm feature, loại leakage như total_pymnt, out_prncp…
INITIAL_FEATURES = [
    # === Hồ sơ tài chính ===
    "loan_amnt",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "application_type",

    # === Lịch sử tín dụng ===
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "pub_rec_bankruptcies",
    "total_acc",

    # === Thông tin khoản vay ===
    "purpose",
    "term",
    "addr_state",

    # === Sử dụng tín dụng ===
    "revol_bal",
    "revol_util",
    "tot_cur_bal",
    "acc_open_past_24mths",
    "bc_open_to_buy",
    "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op",
    "mo_sin_rcnt_tl",
    "mort_acc",
    "mths_since_recent_bc",
    "mths_since_recent_inq",
    "num_accts_ever_120_pd",
    "num_actv_bc_tl",
    "num_il_tl",
    "num_rev_accts",
    "num_tl_op_past_12m",
    "pct_tl_nvr_dlq",
    "total_bal_ex_mort",
    "tot_coll_amt",

    # === Cột cần loại bỏ do tương quan cao (từ DEMO2 corr matrix) ===
    # num_sats, num_rev_tl_bal_gt_0, tot_hi_cred_lim, total_il_high_credit_limit,
    # bc_util, percent_bc_gt_75, total_bc_limit, num_bc_tl, avg_cur_bal,
    # num_bc_sats, total_rev_hi_lim, num_op_rev_tl, num_actv_rev_tl → đã loại

    # === Feature tầm quan trọng thấp (từ DEMO2 RF feature importance < 0.01) ===
    # chargeoff_within_12_mths, delinq_amnt, acc_now_delinq,
    # num_tl_30dpd, num_tl_120dpd_2m, collections_12_mths_ex_med,
    # tax_liens, num_tl_90g_dpd_24m → đã loại

    TARGET_COL,
]

# ─── Cột categorical cần One-Hot Encoding ─────────────────────────────────────
CATEGORICAL_COLS = [
    "purpose",
    "term",
    "home_ownership",
    "verification_status",
    "application_type",
    "emp_length",
    "addr_state",
]

# ─── Cột drop do quá nhiều unique / không có giá trị ─────────────────────────
COLS_TO_DROP = [
    "emp_title",    # quá nhiều unique, chi-square thấp
    "title",        # tương tự emp_title
    "zip_code",     # chi-square thấp, thay bằng addr_state
]

# ─── Ngưỡng outlier ──────────────────────────────────────────────────────────
OUTLIER_CONFIG = {
    "annual_inc": {"upper": 250_000},               # DEMO2: income > 250k là outlier (~1%)
    "revol_bal": {"upper": 90_000},                  # DEMO2: revol_bal > 90k ~ 0.6%
    "revol_util": {"upper": 100.0, "lower": 0.0},   # new_notebook: clip [0, 100]
    "pub_rec": {"upper": 3},                         # DEMO2: pub_rec > 3 ~ 0.38%
    "cr_line_age_months": {"upper": 600},            # new_notebook: ~50 năm
    "mo_sin_old_il_acct": {"upper": 300},
    "mo_sin_old_rev_tl_op": {"quantile": 0.97},
    "mo_sin_rcnt_rev_tl_op": {"quantile": 0.97},
    "mo_sin_rcnt_tl": {"quantile": 0.97},
    "bc_open_to_buy": {"upper": 500_000},
}

# ─── Ngưỡng missing value ─────────────────────────────────────────────────────
MISSING_THRESHOLD = 50.0   # Loại feature có missing > 50% (DEMO2)

# ─── Tham số mô hình ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Random Forest (lần 1 - chọn feature quan trọng)
RF_FEATURE_SELECTION_PARAMS = {
    "n_estimators": 50,
    "random_state": RANDOM_STATE,
}

# Random Forest (lần 2 - huấn luyện chính thức với feature đã lọc)
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_split": 10,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# LightGBM
LGBM_PARAMS = {
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
    # scale_pos_weight tính động dựa trên tỷ lệ lớp
}

# CatBoost
CATBOOST_PARAMS = {
    "auto_class_weights": "Balanced",
    "random_state": RANDOM_STATE,
    "verbose": 0,
}

# ─── Tìm ngưỡng tối ưu ────────────────────────────────────────────────────────
THRESHOLD_RANGE = (0.1, 0.9, 0.01)   # (start, stop, step)
MIN_RECALL_CLASS1 = 0.70              # Ràng buộc: recall lớp 1 (Fully Paid) > 70%

# ─── Hàm chi phí (Cost-based threshold - từ DEMO2) ────────────────────────────
# FP tốn kém hơn FN: cho vay khách vỡ nợ >> không cho vay khách tốt
COST_FN = 1.0     # Bỏ lỡ khách tốt (false negative)
COST_FP = 7.55    # Cho vay nhầm khách xấu (false positive)

# ─── Feature importance threshold ────────────────────────────────────────────
IMPORTANCE_THRESHOLD = 0.01   # Loại feature có importance < 1%
