"""
preprocessing.py — Tiền xử lý dữ liệu vay (Loan Data Preprocessing)

Tổng hợp tốt nhất từ:
  - DEMO2 (1).ipynb: Phân tích feature chi tiết theo từng cột, xử lý outlier
    thủ công, feature chi-square cho categorical, fillna theo group income
  - new_tien_xu_ly_btl_khai_pha (2).ipynb: Xử lý tập trung, clip revol_util,
    chuyển Int64 → int16, xử lý mo_sin_* bằng replace 0 → median,
    xử lý earliest_cr_line thành số tháng, làm sạch lần cuối

Pipeline:
  1. Load & filter loan_status (Fully Paid / Charged Off)
  2. Loại feature missing > 50%
  3. Filter INITIAL_FEATURES (không data leakage)
  4. Xử lý từng feature: missing + outlier + encoding
  5. Map target về 0/1
  6. Save CSV
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, chi2

from config import (
    DATA_PATH, PROCESSED_PATH, TARGET_COL, TARGET_MAP,
    INITIAL_FEATURES, CATEGORICAL_COLS, COLS_TO_DROP,
    OUTLIER_CONFIG, MISSING_THRESHOLD,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & FILTER
# ══════════════════════════════════════════════════════════════════════════════

def load_and_filter_target(path: str) -> pd.DataFrame:
    """
    Đọc CSV và chỉ giữ Fully Paid / Charged Off.
    DEMO2: Current/Late/InGracePeriod bị loại vì chưa có kết quả cuối.
    """
    df = pd.read_csv(path, low_memory=False)
    print(f"[Load] Tổng bản ghi: {len(df):,} | Cột: {df.shape[1]}")

    # Phân phối loan_status ban đầu
    print("\n[Loan Status] Phân phối ban đầu:")
    print(df[TARGET_COL].value_counts())

    # Chỉ giữ 2 trạng thái cuối cùng
    df = df[df[TARGET_COL].isin(["Fully Paid", "Charged Off"])].copy()
    print(f"\n[Filter] Sau khi lọc: {len(df):,} bản ghi")
    return df


def drop_high_missing(df: pd.DataFrame, threshold: float = MISSING_THRESHOLD) -> pd.DataFrame:
    """
    Loại cột có missing > threshold%.
    DEMO2: giữ 93 cột với missing < 50%.
    """
    missing_pct = (df.isnull().sum() / len(df)) * 100
    keep = missing_pct[missing_pct < threshold].index.tolist()
    dropped = [c for c in df.columns if c not in keep]
    print(f"\n[Missing] Loại {len(dropped)} cột missing > {threshold}%: {dropped[:5]}...")
    return df[keep]


def select_initial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lọc theo danh sách INITIAL_FEATURES (đã phân tích kỹ từ DEMO2):
    - Bỏ data leakage (total_pymnt, out_prncp, last_pymnt_amnt, …)
    - Bỏ feature tương quan cao (corr > 0.8)
    - Bỏ feature importance thấp (< 0.01 từ RF sơ bộ)
    """
    available = [c for c in INITIAL_FEATURES if c in df.columns]
    missing_feat = [c for c in INITIAL_FEATURES if c not in df.columns]
    if missing_feat:
        print(f"[Warning] Feature không tồn tại trong data: {missing_feat}")
    df = df[available].copy()
    print(f"\n[Features] Chọn {len(available)} features ban đầu")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. XỬ LÝ TỪNG FEATURE
# ══════════════════════════════════════════════════════════════════════════════

def process_annual_inc(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2: annual_inc > 250,000 là outlier (~1%) → drop
    new_notebook: min < log1p(1000) → thay bằng median (nếu đã log)
    """
    upper = OUTLIER_CONFIG["annual_inc"]["upper"]
    n_before = len(df)
    df = df[df["annual_inc"] <= upper]
    print(f"[annual_inc] Drop outlier > {upper:,}: {n_before - len(df):,} bản ghi")
    return df


def process_revol_bal(df: pd.DataFrame) -> pd.DataFrame:
    """DEMO2: revol_bal > 90,000 ~ 0.6% → drop"""
    upper = OUTLIER_CONFIG["revol_bal"]["upper"]
    df = df[df["revol_bal"] < upper + 1]
    return df


def process_revol_util(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2: fillna với mean
    new_notebook: clip về [0, 100] (max=126 là không hợp lý)
    """
    df["revol_util"] = df["revol_util"].fillna(df["revol_util"].mean())
    df["revol_util"] = df["revol_util"].clip(lower=0, upper=100)
    return df


def process_pub_rec(df: pd.DataFrame) -> pd.DataFrame:
    """DEMO2: pub_rec > 3 ~ 0.38% → drop"""
    df = df[df["pub_rec"] < OUTLIER_CONFIG["pub_rec"]["upper"]]
    return df


def process_pub_rec_bankruptcies(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2: fillna theo group annual_income (thay vì mean toàn bộ)
    Lý do: income thấp → bankruptcies cao hơn → group reflect thực tế hơn
    """
    def income_category(income):
        if income < 50_000:    return "cat1"
        elif income < 100_000: return "cat2"
        elif income < 150_000: return "cat3"
        elif income < 200_000: return "cat4"
        else:                  return "cat5"

    df["_inc_cat"] = df["annual_inc"].apply(income_category)
    df["pub_rec_bankruptcies"] = df["pub_rec_bankruptcies"].fillna(
        df.groupby("_inc_cat")["pub_rec_bankruptcies"].transform("mean")
    )
    df = df.drop("_inc_cat", axis=1)
    return df


def process_dti(df: pd.DataFrame) -> pd.DataFrame:
    """new_notebook: dropna dti (tỷ lệ nợ/thu nhập - quan trọng)"""
    df = df.dropna(subset=["dti"])
    return df


def process_term(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2: ' 36 months' → int 36
    DEMO2: correlation với loan_status: term=60 có tỷ lệ charge off gấp đôi
    """
    if df["term"].dtype == object:
        df["term"] = df["term"].str.strip().str[:2].astype(int)
    return df


def process_earliest_cr_line(df: pd.DataFrame) -> pd.DataFrame:
    """
    new_notebook: chuyển earliest_cr_line thành tuổi tín dụng (tháng)
    - Thay 'Unknown' bằng NaN → fillna median
    - clip upper = 600 tháng (~50 năm)
    """
    df["earliest_cr_line"] = df["earliest_cr_line"].replace("Unknown", np.nan)
    df["earliest_cr_line"] = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    ref_date = pd.Timestamp("2018-01-01")   # Reference: end of dataset period
    df["cr_line_age_months"] = (
        (ref_date - df["earliest_cr_line"]).dt.days / 30.44
    ).round().astype("float32")
    df["cr_line_age_months"] = df["cr_line_age_months"].clip(
        lower=0, upper=OUTLIER_CONFIG["cr_line_age_months"]["upper"]
    )
    df["cr_line_age_months"] = df["cr_line_age_months"].fillna(df["cr_line_age_months"].median())
    df = df.drop("earliest_cr_line", axis=1)
    return df


def process_mo_sin_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    new_notebook: Nhiều giá trị 0 trong mo_sin_* thực ra là missing
    → replace 0 → NaN → fillna median
    Sau đó cap ở 97th percentile
    """
    mo_sin_cols = [c for c in df.columns if c.startswith("mo_sin_")]
    for col in mo_sin_cols:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan).fillna(df[col].median())
            cap = df[col].quantile(0.97)
            df[col] = df[col].clip(upper=cap)
    return df


def process_mths_since_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2: mths_since_recent_bc và mths_since_recent_inq có nhiều missing
    new_notebook: tạo flag is_missing + điền median
    """
    for col in ["mths_since_recent_bc", "mths_since_recent_inq"]:
        if col in df.columns:
            df[f"{col}_nan_flag"] = df[col].isnull().astype(int)
            df[col] = df[col].fillna(df[col].median())
    return df


def process_bc_open_to_buy(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2: max = 500,000 → outlier
    new_notebook: upper = 500,000 (clip)
    """
    if "bc_open_to_buy" in df.columns:
        df["bc_open_to_buy"] = df["bc_open_to_buy"].fillna(df["bc_open_to_buy"].median())
        df["bc_open_to_buy"] = df["bc_open_to_buy"].clip(upper=OUTLIER_CONFIG["bc_open_to_buy"]["upper"])
    return df


def process_mort_acc(df: pd.DataFrame) -> pd.DataFrame:
    """DEMO2: mort_acc fillna với mode theo group total_acc"""
    if "mort_acc" in df.columns:
        total_acc_mean_mort = df.groupby("total_acc")["mort_acc"].mean()
        df["mort_acc"] = df.apply(
            lambda r: total_acc_mean_mort.get(r["total_acc"], df["mort_acc"].median())
            if pd.isnull(r["mort_acc"]) else r["mort_acc"],
            axis=1
        )
    return df


def process_num_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2: các cột num_accts_ever_120_pd, num_il_tl, num_rev_accts, num_tl_op_past_12m
    → dropna, cap ở 97th percentile
    """
    num_cols = ["num_accts_ever_120_pd", "num_il_tl", "num_rev_accts", "num_tl_op_past_12m",
                "total_bal_ex_mort", "tot_coll_amt", "acc_open_past_24mths", "delinq_2yrs"]
    for col in num_cols:
        if col in df.columns:
            df = df.dropna(subset=[col])
            cap = df[col].quantile(0.97)
            df[col] = df[col].clip(upper=cap)
    return df


def process_int_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    new_notebook: Cột Int64 không cần thiết → int16
    Cột có thập phân không hợp lý (inq_last_6mths) → làm tròn
    """
    int64_cols = df.select_dtypes(include="Int64").columns
    if len(int64_cols) > 0:
        df[int64_cols] = df[int64_cols].astype("int16")

    # inq_last_6mths: số lần hỏi tín dụng phải là số nguyên
    if "inq_last_6mths" in df.columns:
        df["inq_last_6mths"] = df["inq_last_6mths"].round().astype("int16")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING (Categorical)
# ══════════════════════════════════════════════════════════════════════════════

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    DEMO2 + new_notebook:
    - addr_state: One-Hot (50 states → drop_first)
    - purpose: One-Hot (DEMO2: small_business có tỷ lệ charge-off cao nhất)
    - term: đã chuyển thành int → get_dummies
    - home_ownership, verification_status, application_type, emp_length: One-Hot
    """
    cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
    print(f"\n[Encoding] One-Hot encode: {cat_cols}")

    for col in cat_cols:
        if col == "term":
            # Term đã là int, encode trực tiếp
            dummies = pd.get_dummies(df[col], prefix="term", drop_first=True, dtype=int)
        else:
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True, dtype=int)
        df = pd.concat([df.drop(col, axis=1), dummies], axis=1)

    # Drop các cột ít giá trị (chi-square thấp từ DEMO2)
    drop_cols = [c for c in COLS_TO_DROP if c in df.columns]
    df = df.drop(drop_cols, axis=1)
    print(f"[Encoding] Drop {drop_cols}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4. TARGET MAPPING + FINAL CLEAN
# ══════════════════════════════════════════════════════════════════════════════

def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Fully Paid → 1, Charged Off → 0"""
    df[TARGET_COL] = df[TARGET_COL].map(TARGET_MAP)
    print(f"\n[Target] Phân phối sau mapping:")
    print(df[TARGET_COL].value_counts())
    print(f"  → Tỷ lệ Charged Off: {(df[TARGET_COL] == 0).mean():.2%}")
    return df


def final_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    new_notebook: Làm sạch lần cuối
    - bool cols → int
    - Kiểm tra NaN còn lại
    """
    # Bool → int
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Fillna numeric còn lại bằng median
    num_cols = df.select_dtypes(include=["float64", "float32", "int16", "int32", "int64"]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # Drop nếu còn NaN (cột không numeric)
    remaining_na = df.isnull().sum().sum()
    if remaining_na > 0:
        print(f"[Warning] Còn {remaining_na} NaN → dropna")
        df = df.dropna()

    print(f"\n[Final] Shape: {df.shape}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 5. VISUALIZATION HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def plot_missing_values(df: pd.DataFrame, title: str = "% Missing Values") -> None:
    """DEMO2: Bar chart % missing value từng feature"""
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values()
    missing_pct = missing_pct[missing_pct > 0]
    if missing_pct.empty:
        print("Không có missing value")
        return
    plt.figure(figsize=(18, 4), dpi=300)
    sns.barplot(x=missing_pct.index, y=missing_pct.values, palette="viridis")
    plt.xticks(rotation=90)
    plt.title(title)
    plt.ylabel("% Missing")
    plt.tight_layout()
    plt.show()


def plot_target_distribution(df: pd.DataFrame) -> None:
    """Phân phối loan_status"""
    plt.figure(figsize=(6, 4))
    sns.countplot(x=TARGET_COL, data=df, palette="viridis")
    plt.title("Loan Status Distribution")
    plt.show()


def plot_numeric_correlation(df: pd.DataFrame) -> None:
    """DEMO2: Correlation của numeric features với target"""
    num_df = df.select_dtypes(include=["number"]).copy()
    if TARGET_COL in num_df.columns:
        corr = num_df.corr()[TARGET_COL].drop(TARGET_COL).abs().sort_values()
        plt.figure(figsize=(8, 4), dpi=120)
        corr.plot(kind="bar", cmap="viridis")
        plt.xticks(rotation=90)
        plt.title("Correlation with Loan Status (abs)")
        plt.tight_layout()
        plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 6. PIPELINE CHÍNH
# ══════════════════════════════════════════════════════════════════════════════

def run_preprocessing(data_path: str = DATA_PATH, save_path: str = PROCESSED_PATH) -> pd.DataFrame:
    """
    Chạy toàn bộ pipeline tiền xử lý.
    Kết hợp tốt nhất từ DEMO2 (phân tích feature kỹ) và new_notebook (clean code).
    """
    print("=" * 60)
    print("  LOAN DATA PREPROCESSING PIPELINE")
    print("=" * 60)

    # 1. Load
    df = load_and_filter_target(data_path)

    # 2. Drop high missing
    df = drop_high_missing(df, MISSING_THRESHOLD)

    # 3. Filter features (loại leakage, corr cao, importance thấp)
    df = select_initial_features(df)

    # 4. Xử lý từng feature (kết hợp 2 notebook)
    df = process_annual_inc(df)
    df = process_term(df)
    df = process_earliest_cr_line(df)
    df = process_revol_bal(df)
    df = process_revol_util(df)
    df = process_pub_rec(df)
    df = process_pub_rec_bankruptcies(df)
    df = process_dti(df)
    df = process_mo_sin_columns(df)
    df = process_mths_since_columns(df)
    df = process_bc_open_to_buy(df)
    df = process_mort_acc(df)
    df = process_num_columns(df)
    df = process_int_columns(df)

    # 5. Encode categorical
    df = encode_categorical(df)

    # 6. Encode target
    df = encode_target(df)

    # 7. Final clean
    df = final_clean(df)

    # 8. Save
    df.to_csv(save_path, index=False)
    print(f"\n[Save] Lưu vào: {save_path}")
    print("=" * 60)
    return df


if __name__ == "__main__":
    df = run_preprocessing()
    print("\nSample:")
    print(df.head())
