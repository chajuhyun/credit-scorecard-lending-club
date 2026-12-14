"""개인신용평가 모형과 신용평점표(Score Card) 개발

Lending Club 2015 대출 데이터 (421,094행 × 74열)로 아래 9단계를 진행한다.
  1. 데이터 입수 및 탐색      2. 우불량 정의            3. 데이터 분리 및 전처리
  4. 상관성 검토 및 변수 선별  5. Fine Classing         6. Coarse Classing
  7. PD 모델링               8. 신용평점표 제작 및 적용  9. 대출 승인 기준 설정

사용:
  python credit_scorecard.py loan_2015.csv results     # 실제 데이터
  python credit_scorecard.py --demo results_demo        # 가짜 데이터로 전체 흐름만 점검
"""
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp, kstest, mannwhitneyu
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

OUT = Path("results")


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=100)
    plt.close()


# ════════════════════════════════════════════ 1. 데이터 입수 및 탐색
def load_data(src):
    loan_data = src if isinstance(src, pd.DataFrame) else pd.read_csv(src, low_memory=False)
    loan_data.info()

    target = loan_data.isnull().sum()
    na_col_num = len(target.loc[target > 0])
    print(na_col_num, f"{na_col_num / len(target):.2%}")

    # 결측치가 80% 이상인 열 조회 후 삭제
    na_values = loan_data.isnull().mean()
    na_col = na_values[na_values > 0.8].index
    loan_data_2 = loan_data.drop(columns=na_col)

    # 불필요 변수 제거: 식별자, grade의 하위변수, 대출 신청 시점과 관계없는 회수 정보, 미래 정보
    unused = ["id", "member_id", "sub_grade", "emp_title", "url", "desc", "title", "zip_code",
              "total_rec_prncp", "total_rec_late_fee", "recoveries", "collection_recovery_fee",
              "next_pymnt_d"]
    loan_data_2 = loan_data_2.drop(columns=[c for c in unused if c in loan_data_2.columns])
    return loan_data_2


# ════════════════════════════════════════════ 2. 우불량 정의
def define_good_bad(loan_data_2):
    # 연체 30일 미만은 우량(1), 장기연체·면책·부도는 불량(0)
    # 신용점수는 우량일수록 높아야 하므로 일반적인 라벨링과 반대로 우량을 1로 둔다
    loan_data_2["good_bad"] = loan_data_2.loan_status.map(
        lambda x: 0 if x in ["Charged Off", "Default", "Late (31-120 days)"] else 1).astype("int8")
    return loan_data_2.drop(columns=["loan_status"]).copy()


# ════════════════════════════════════════════ 3. 데이터 분리 및 전처리
def loan_term_convert(df, column):
    df[column] = df[column].str.replace(" months", "").astype("int16")


def emp_length_convert(df, column):
    df[column] = df[column].str.replace("+ years", "", regex=False)
    df[column] = df[column].str.replace(" years", "")
    df[column] = df[column].str.replace(" year", "")
    df[column] = df[column].str.replace("< 1", "0")
    df[column] = df[column].str.replace("n/a", "0")
    df[column] = df[column].fillna(0).astype("int8")


# 변수를 datetime 형식으로 변환해주고 현재(2020년 8월 1일)로부터 경과월을 파생변수로 추가해 생성
def date_columns(df, column):
    today = pd.to_datetime("2020-08-01")
    df[column] = pd.to_datetime(df[column], format="%b-%y")
    # 개월수 계산 : (연도의 차이 * 12 + 월의 차이)
    df["mths_since_" + column] = (today.year - df[column].dt.year) * 12 + today.month - df[column].dt.month
    # 경과개월수가 음수(날짜가 2020년 8월 1일 전)인 경우 1900년대로 추정되므로 경과월수의 최댓값으로 변환
    mx = df["mths_since_" + column].max()
    df["mths_since_" + column] = df["mths_since_" + column].map(lambda x: mx if x < 0 else x)
    df.drop(columns=[column], inplace=True)


def preprocess(X):
    loan_term_convert(X, "term")
    emp_length_convert(X, "emp_length")
    date_columns(X, "earliest_cr_line")
    date_columns(X, "issue_d")            # 대출 실행월
    date_columns(X, "last_pymnt_d")       # 마지막 상환월
    date_columns(X, "last_credit_pull_d") # 마지막 신용 인출월


# ════════════════════════════════════════════ 4. 상관성 검토 및 변수 선별
def select_variables(X_train, y_train):
    # 범주형 변수와 수치형 변수 분리
    X_train_cat = X_train.select_dtypes(exclude="number").copy()
    X_train_num = X_train.select_dtypes(include="number").copy()

    # 명목형 변수 : 카이제곱 독립성 검정
    chi_check = {"Feature": [], "p-value": []}
    for column in X_train_cat.columns:
        chi, p, dof, ex = chi2_contingency(pd.crosstab(y_train, X_train[column]))
        chi_check["Feature"].append(column)
        chi_check["p-value"].append(p)
    chi2_result = pd.DataFrame(chi_check).sort_values(by="p-value", ignore_index=True)
    print(chi2_result)

    # 수치형 변수 : 정규성 KS 검정 → 대부분 정규성을 만족하지 않으므로 Mann-Whitney U 검정
    for col in X_train_num.columns:
        data = X_train_num[col]
        # 평균·표준편차로 표준화한 뒤 표준정규분포와 비교 (= args=(mean, std)와 같은 검정)
        p_value = kstest((data - data.mean()) / data.std(), "norm",
                         alternative="two-sided", nan_policy="omit").pvalue
        print(f"{col} kstest result : {p_value:.4f}")

    X_train_num = X_train_num.fillna(X_train_num.mean(skipna=True, numeric_only=True))
    mann_whitney_check = {"column": [], "p_value": []}
    for col in X_train_num.columns:
        good = X_train_num.loc[y_train.loc[y_train == 1].index, col]
        bad = X_train_num.loc[y_train.loc[y_train == 0].index, col]
        mann_whitney_check["column"].append(col)
        mann_whitney_check["p_value"].append(mannwhitneyu(good, bad).pvalue)
    mann_whitney_table = pd.DataFrame(mann_whitney_check).sort_values(
        by="p_value", ascending=False, ignore_index=True)
    print(mann_whitney_table)

    # 수치형 설명변수 간 선형상관관계 검토 (Lower Triangle heatmap)
    fig, ax = plt.subplots(figsize=(15, 15))
    corrmat = X_train_num.corr()
    mask = np.triu(np.ones_like(corrmat, dtype="bool"))
    import seaborn as sns
    sns.heatmap(corrmat, cmap="coolwarm", annot=True, square=True, fmt=".1f", mask=mask, cbar=False)
    save("4_corr_heatmap.png")

    num_corr_dict = {"col": [], "corr": []}
    for col1, col2 in combinations(X_train_num.columns, 2):
        num_corr_dict["col"].append(f"{col1} - {col2}")
        num_corr_dict["corr"].append(X_train_num[[col1, col2]].corr().iloc[0, 1])
    num_corr_dict_result = pd.DataFrame(num_corr_dict).sort_values(by="corr", ascending=False)
    print(num_corr_dict_result.head(10))

    # 삭제할 변수 목록
    drop_column_lst = []
    drop_column_lst.extend(chi2_result.iloc[4:, 0].to_list())          # 명목형: 상위 4개만 사용
    drop_column_lst += mann_whitney_table.iloc[:7, 0].to_list()        # 수치형: 유의하지 않은 변수
    drop_column_lst.extend(["funded_amnt", "total_pymnt_inv", "out_prncp_inv", "funded_amnt_inv"])  # 선형상관 높은 변수
    return list(set(drop_column_lst))


def col_to_drop(df, columns_lst):
    df.drop(columns=[c for c in columns_lst if c in df.columns], inplace=True)


# ════════════════════════════════════════════ 5. Fine Classing
def woe_discrete(df, cat_variable_name, y_df):
    df = pd.concat([df[cat_variable_name], y_df], axis=1)
    df = df.groupby(df.columns[0], as_index=False)[df.columns[1]].agg(["count", "mean"])
    df.columns = [df.columns[0], "n_obs", "prop_good"]
    df["prop_bad"] = 1 - df["prop_good"]
    df["prop_n_obs"] = df["n_obs"] / df["n_obs"].sum()
    df["n_bad"] = df["prop_bad"] * df["n_obs"]
    df["n_good"] = (1 - df["prop_bad"]) * df["n_obs"]
    df["prop_n_good"] = df["n_good"] / df["n_good"].sum()
    df["prop_n_bad"] = df["n_bad"] / df["n_bad"].sum()
    df["WoE"] = np.log(df["prop_n_good"] / df["prop_n_bad"])
    df = df.sort_values(by="WoE").reset_index(drop=True)
    df["diff_prop_good"] = df["prop_good"].diff().abs()
    df["diff_WoE"] = df["WoE"].diff().abs()
    df["IV"] = (df["prop_n_good"] - df["prop_n_bad"]) * df["WoE"]
    df["IV"] = df["IV"].sum()
    return df


def woe_ordered_continuous(df, cont_variable_name, y_df):
    df = pd.concat([df[cont_variable_name], y_df], axis=1)
    df = df.groupby(df.columns[0], as_index=False, observed=False)[df.columns[1]].agg(["count", "mean"])
    df.columns = [df.columns[0], "n_obs", "prop_good"]
    df["prop_bad"] = 1 - df["prop_good"]
    df["prop_n_obs"] = df["n_obs"] / df["n_obs"].sum()
    df["n_bad"] = df["prop_bad"] * df["n_obs"]
    df["n_good"] = (1 - df["prop_bad"]) * df["n_obs"]
    df["prop_n_good"] = df["n_good"] / df["n_good"].sum()
    df["prop_n_bad"] = df["n_bad"] / df["n_bad"].sum()
    df["WoE"] = np.log(df["prop_n_good"] / df["prop_n_bad"])
    # 순서가 있는 구간이므로 WoE로 정렬하지 않는다
    df["diff_prop_good"] = df["prop_good"].diff().abs()
    df["diff_WoE"] = df["WoE"].diff().abs()
    df["IV"] = (df["prop_n_good"] - df["prop_n_bad"]) * df["WoE"]
    df["IV"] = df["IV"].replace([np.inf, -np.inf], np.nan).sum()
    return df


def plot_by_woe(df_WoE, name, rotation_of_xticks=0):
    x = np.array(df_WoE.iloc[:, 0].astype(str))
    y = df_WoE["WoE"]
    plt.figure(figsize=(18, 6))
    plt.plot(x, y, marker="o", linestyle="--", color="k")
    plt.xlabel(df_WoE.columns[0])
    plt.ylabel("Weight Of Evidence")
    plt.title(str("Weight Of Evidence by " + df_WoE.columns[0]))
    plt.xticks(rotation=rotation_of_xticks)
    save(name)


# 수치형 변수의 Fine Classing 범위 (극단값이 있는 변수는 자료가 몰린 구간으로 범위를 제한)
FINE_RANGE = {"annual_inc": 403750, "dti": 40, "inq_last_6mths": 6}
FINE_VARS = ["term", "int_rate", "installment", "emp_length", "annual_inc", "dti", "total_pymnt",
             "total_rec_int", "inq_last_6mths", "mths_since_earliest_cr_line", "mths_since_issue_d",
             "mths_since_last_pymnt_d", "mths_since_last_credit_pull_d"]


def fine_classing(X_train_prepr, y_train_prepr):
    (OUT / "5_woe").mkdir(exist_ok=True)
    iv = {}
    for col in ["grade", "purpose", "verification_status", "initial_list_status"]:
        df_temp = woe_discrete(X_train_prepr, col, y_train_prepr)
        plot_by_woe(df_temp, f"5_woe/{col}.png", 90)
        iv[col] = df_temp["IV"].iloc[0]
    for col in [c for c in FINE_VARS if c in X_train_prepr.columns]:
        X_2 = X_train_prepr
        if col in FINE_RANGE:
            X_2 = X_train_prepr.loc[X_train_prepr[col] <= FINE_RANGE[col], :].copy()
        X_2 = X_2.copy()
        bins = 11 if col == "emp_length" else (X_2[col].nunique() if X_2[col].nunique() <= 20 else 20)
        X_2[col + "_factor"] = pd.cut(X_2[col], bins)
        df_temp = woe_ordered_continuous(X_2, col + "_factor", y_train_prepr[X_2.index])
        plot_by_woe(df_temp, f"5_woe/{col}.png", 90)
        iv[col] = df_temp["IV"].iloc[0]
    iv = pd.Series(iv, name="IV").sort_values(ascending=False)
    iv.to_csv(OUT / "5_IV.csv")
    print(iv)


# ════════════════════════════════════════════ 6. Coarse Classing
def GBIndex(df):
    if df["prop_n_good"] > df["prop_n_bad"]:
        return df["prop_n_good"] / (df["prop_n_bad"] + 0.001) * 100
    else:
        return df["prop_n_bad"] / (df["prop_n_good"] + 0.001) * 100


COARSE_BINS = {"int_rate": 5, "mths_since_earliest_cr_line": 5, "mths_since_issue_d": 5,
               "mths_since_last_pymnt_d": 5}


def coarse_classing(X_train_prepr, y_train_prepr):
    rows = []
    for col in ["grade", "purpose", "verification_status", "initial_list_status"]:
        df_temp = woe_discrete(X_train_prepr, col, y_train_prepr)
        df_temp["GBIndex"] = df_temp.apply(GBIndex, axis=1)
        df_temp["GBIndex_diff"] = df_temp["GBIndex"].diff()
        rows.append(df_temp.rename(columns={col: "bin"}).assign(variable=col))
    for col, n in COARSE_BINS.items():
        X_2 = X_train_prepr.copy()
        X_2[col + "_factor"] = pd.cut(X_2[col], n)
        df_temp = woe_ordered_continuous(X_2, col + "_factor", y_train_prepr)
        df_temp["GBIndex"] = df_temp.apply(GBIndex, axis=1)
        df_temp["GBIndex_diff"] = df_temp["GBIndex"].diff()
        rows.append(df_temp.rename(columns={col + "_factor": "bin"}).assign(variable=col))
    pd.concat(rows).to_csv(OUT / "6_coarse_GBIndex.csv", index=False)


# 구간 더미변수화: 테스트 데이터에도 동일하게 적용해야 하므로 Pipeline에 넣을 클래스로 만든다
class WoE_Binning(BaseEstimator, TransformerMixin):
    # 클래스 초기화
    def __init__(self, X):
        self.X = X

    # Pipeline 메소드에서 fit메소드를 요구하므로 형식적으로 만들어줌
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # 범주형 변수 추가
        X_new = X.loc[:, "grade:A":"grade:B"]
        X_new["grade:C-E"] = X.loc[:, "grade:C":"grade:E"].sum(axis=1)
        X_new["grade:F"] = X.loc[:, "grade:F"]
        X_new["grade:G"] = X.loc[:, "grade:G"]
        X_new = pd.concat([X_new, X.loc[:, "verification_status:Not Verified":"verification_status:Verified"]], axis=1)
        X_new["purpose:credit_card"] = X.loc[:, "purpose:credit_card"]
        X_new["purpose:renewable_energy"] = X.loc[:, "purpose:renewable_energy"]
        X_new["purpose:small_business&moving"] = X.loc[:, ["purpose:small_business", "purpose:moving"]].sum(axis=1)
        X_new["purpose:house&medical"] = X.loc[:, ["purpose:house", "purpose:medical"]].sum(axis=1)
        X_new["purpose:major_purchase&other"] = X.loc[:, ["purpose:major_purchase", "purpose:other"]].sum(axis=1)
        X_new["purpose:consolid&vacation&home_imprv&car"] = X.loc[:, [
            "purpose:debt_consolidation", "purpose:vacation", "purpose:home_improvement", "purpose:car"]].sum(axis=1)
        X_new = pd.concat([X_new, X.loc[:, ["initial_list_status:f", "initial_list_status:w"]]], axis=1)

        # 구간화된 수치형변수 추가
        X_new["term:36"] = X.term.map(lambda x: 1 if x == 36 else 0)
        X_new["term:60"] = X.term.map(lambda x: 1 if x == 60 else 0)

        X_new["int_rate:<10.054"] = X.int_rate.map(lambda x: 1 if x < 10.054 else 0)
        X_new["int_rate:10.054-14.788"] = X.int_rate.map(lambda x: 1 if x >= 10.054 and x < 14.788 else 0)
        X_new["int_rate:14.788-19.522"] = X.int_rate.map(lambda x: 1 if x >= 14.788 and x < 19.522 else 0)
        X_new["int_rate:19.522-24.256"] = X.int_rate.map(lambda x: 1 if x >= 19.522 and x < 24.256 else 0)
        X_new["int_rate:>24.256"] = X.int_rate.map(lambda x: 1 if x >= 24.256 else 0)

        X_new["annual_inc:<42187.5"] = X.annual_inc.map(lambda x: 1 if x < 42187.5 else 0)
        X_new["annual_inc:42187.5-84375"] = X.annual_inc.map(lambda x: 1 if x >= 42187.5 and x < 84375 else 0)
        X_new["annual_inc:84375-126562.5"] = X.annual_inc.map(lambda x: 1 if x >= 84375 and x < 126562.5 else 0)
        X_new["annual_inc:126562.5-168750"] = X.annual_inc.map(lambda x: 1 if x >= 126562.5 and x < 168750 else 0)
        X_new["annual_inc:>168750"] = X.annual_inc.map(lambda x: 1 if x >= 168750 else 0)

        X_new["dti:<16.25"] = X.dti.map(lambda x: 1 if x < 16.25 else 0)
        X_new["dti:16.25-28.43"] = X.dti.map(lambda x: 1 if x >= 16.25 and x < 28.43 else 0)
        X_new["dti:>28.43"] = X.dti.map(lambda x: 1 if x >= 28.43 else 0)

        X_new["inq_last_6mths:=0"] = X.inq_last_6mths.map(lambda x: 1 if x == 0 else 0)
        X_new["inq_last_6mths:=1"] = X.inq_last_6mths.map(lambda x: 1 if x == 1 else 0)
        X_new["inq_last_6mths:=2"] = X.inq_last_6mths.map(lambda x: 1 if x == 2 else 0)
        X_new["inq_last_6mths:=3"] = X.inq_last_6mths.map(lambda x: 1 if x == 3 else 0)
        X_new["inq_last_6mths:>4.0"] = X.inq_last_6mths.map(lambda x: 1 if x >= 4.0 else 0)

        X_new["total_pymnt:<6037.62"] = X.total_pymnt.map(lambda x: 1 if x < 6037.62 else 0)
        X_new["total_pymnt:6037.62-9935.87"] = X.total_pymnt.map(lambda x: 1 if x >= 6037.62 and x < 9935.87 else 0)
        X_new["total_pymnt:9935.87-13845.12"] = X.total_pymnt.map(lambda x: 1 if x >= 9935.87 and x < 13845.12 else 0)
        X_new["total_pymnt:>13835.12"] = X.total_pymnt.map(lambda x: 1 if x >= 13835.12 else 0)

        X_new["mths_since_earliest_cr_line:<198.2"] = X.mths_since_earliest_cr_line.map(lambda x: 1 if x < 198.2 else 0)
        X_new["mths_since_earliest_cr_line:198.2-303.4"] = X.mths_since_earliest_cr_line.map(lambda x: 1 if x >= 198.2 and x < 303.4 else 0)
        X_new["mths_since_earliest_cr_line:303.4-408.6"] = X.mths_since_earliest_cr_line.map(lambda x: 1 if x >= 303.4 and x < 408.6 else 0)
        X_new["mths_since_earliest_cr_line:408.6-513.8"] = X.mths_since_earliest_cr_line.map(lambda x: 1 if x >= 408.6 and x < 513.8 else 0)
        X_new["mths_since_earliest_cr_line:>513.8"] = X.mths_since_earliest_cr_line.map(lambda x: 1 if x >= 513.8 else 0)

        X_new["mths_since_issue_d:<58.2"] = X.mths_since_issue_d.map(lambda x: 1 if x < 58.2 else 0)
        X_new["mths_since_issue_d:58.2-60.4"] = X.mths_since_issue_d.map(lambda x: 1 if x >= 58.2 and x < 60.4 else 0)
        X_new["mths_since_issue_d:60.4-62.6"] = X.mths_since_issue_d.map(lambda x: 1 if x >= 60.4 and x < 62.6 else 0)
        X_new["mths_since_issue_d:62.6-64.8"] = X.mths_since_issue_d.map(lambda x: 1 if x >= 62.6 and x < 64.8 else 0)
        X_new["mths_since_issue_d:>64.8"] = X.mths_since_issue_d.map(lambda x: 1 if x >= 64.8 else 0)

        X_new["mths_since_last_pymnt_d:<57.4"] = X.mths_since_last_pymnt_d.map(lambda x: 1 if x < 57.4 else 0)
        X_new["mths_since_last_pymnt_d:57.4-59.8"] = X.mths_since_last_pymnt_d.map(lambda x: 1 if x >= 57.4 and x < 59.8 else 0)
        X_new["mths_since_last_pymnt_d:59.8-62.2"] = X.mths_since_last_pymnt_d.map(lambda x: 1 if x >= 59.8 and x < 62.2 else 0)
        X_new["mths_since_last_pymnt_d:62.2-64.6"] = X.mths_since_last_pymnt_d.map(lambda x: 1 if x >= 62.2 and x < 64.6 else 0)
        X_new["mths_since_last_pymnt_d:>64.6"] = X.mths_since_last_pymnt_d.map(lambda x: 1 if x >= 64.6 else 0)

        return X_new


# ════════════════════════════════════════════ 7. PD 모델링
def pd_modeling(X_train_dummy, y_train, X_test_dummy, y_test):
    lr_model = LogisticRegression(max_iter=1000, class_weight="balanced")
    woe_transform = WoE_Binning(X_train_dummy)
    pipeline = Pipeline(steps=[("woe", woe_transform), ("model", lr_model)])

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    scores = cross_val_score(pipeline, X=X_train_dummy, y=y_train, scoring="roc_auc", cv=cv)
    AUROC = scores.mean()
    print("CV AUROC", AUROC)

    pipeline.fit(X_train_dummy, y_train)

    # 테이블에 회귀계수, 절편값 추가
    X_train_woe_transformed = woe_transform.fit_transform(X_train_dummy)
    feature_name = X_train_woe_transformed.columns
    summary_table = pd.DataFrame(data=feature_name, columns=["Feature_name"])
    summary_table["Coefficients"] = pipeline["model"].coef_.reshape(-1, 1)
    summary_table.index += 1
    summary_table.loc[0] = ["Intercept", pipeline["model"].intercept_[0]]
    summary_table = summary_table.sort_index()

    # 부도 예측
    y_hat_test = pipeline.predict(X_test_dummy)
    y_hat_test_proba = pipeline.predict_proba(X_test_dummy)[:, 1]
    y_test_temp = y_test.reset_index(drop=True).copy()
    y_test_proba = pd.concat([y_test_temp, pd.DataFrame(y_hat_test_proba), pd.DataFrame(y_hat_test)], axis=1)
    y_test_proba.columns = ["y_test_class_actual", "y_hat_test_proba", "y_hat_test"]

    confussion_matrix = pd.crosstab(y_test_proba["y_test_class_actual"], y_test_proba["y_hat_test"], margins=True)
    print(confussion_matrix)
    metrics = {"recall": recall_score(y_test_proba["y_test_class_actual"], y_test_proba["y_hat_test"]),
               "precision": precision_score(y_test_proba["y_test_class_actual"], y_test_proba["y_hat_test"]),
               "f1": f1_score(y_test_proba["y_test_class_actual"], y_test_proba["y_hat_test"]),
               "auroc": roc_auc_score(y_test_proba["y_test_class_actual"], y_test_proba["y_hat_test_proba"]),
               "cv_auroc": AUROC}
    pd.Series(metrics).to_csv(OUT / "7_metrics.csv")
    confussion_matrix.to_csv(OUT / "7_confusion_matrix.csv")
    print(metrics)

    fpr, tpr, thre_roc = roc_curve(y_test_proba["y_test_class_actual"], y_test_proba["y_hat_test_proba"])
    plt.plot(fpr, tpr)
    plt.plot(fpr, fpr, linestyle="--", color="k")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve")
    save("7_roc.png")
    return pipeline, woe_transform, summary_table, y_test_proba, (fpr, tpr, thre_roc)


# ════════════════════════════════════════════ 8. 신용평점표 제작 및 적용
def make_scorecard(summary_table):
    # 0 가중치 항목 생성: purpose 변수에서 제외한 범주
    reference_category = ["purpose:wedding", "purpose:educational"]
    df_ref_category = pd.DataFrame(reference_category, columns=["Feature_name"])
    df_ref_category["Coefficients"] = 0
    df_scorecard_pod = pd.concat([summary_table, df_ref_category], axis=0).reset_index(drop=True)

    # 보정된 추정치 = 회귀계수 추정치 - 가장 작은 회귀계수 추정치
    df_scorecard_pod["adjusted_coef"] = df_scorecard_pod["Coefficients"] - min(df_scorecard_pod["Coefficients"])

    # 평점 = 보정된 추정치 × POD / log(2)
    pod = 20
    df_scorecard_pod["Score - Calculation"] = round(df_scorecard_pod["adjusted_coef"] * pod / np.log(2))
    df_scorecard_pod["Original_feature_name"] = df_scorecard_pod["Feature_name"].str.split(":").str[0]
    print(df_scorecard_pod.groupby("Original_feature_name")["Score - Calculation"].agg(["max", "min"]).sum())

    # min and max thresholds
    min_score = 0
    max_score = 1000

    # scorecard의 모든 우량조건을 만족할 때 1000점, 모든 불량조건을 만족할 때 0점이 되도록 점수 표준화
    min_sum_score = df_scorecard_pod.groupby("Original_feature_name")["Score - Calculation"].min().sum()
    max_sum_score = df_scorecard_pod.groupby("Original_feature_name")["Score - Calculation"].max().sum()
    df_scorecard_pod["Score - Preliminary"] = df_scorecard_pod["Score - Calculation"] * (max_score - min_score) / (max_sum_score - min_sum_score)

    # Intercept 계산 : 평가를 하지 않았을 때 기본점수(최저점수가 아님)
    df_scorecard_pod.loc[0, "Score - Preliminary"] = ((df_scorecard_pod.loc[0, "Score - Calculation"] - min_sum_score)
                                                     * (max_score - min_score) / (max_sum_score - min_sum_score)) + min_score
    df_scorecard_pod["Score - Preliminary_round"] = df_scorecard_pod["Score - Preliminary"].round()

    # 반올림 오차 보정: 최대값·최소값 범주 중 1점 올릴 때 오차가 가장 적은 범주를 찾아 1점씩 올린다
    df_scorecard_pod["diff"] = df_scorecard_pod["Score - Preliminary"] - df_scorecard_pod["Score - Preliminary_round"]
    df_scorecard_pod["Score - Final"] = df_scorecard_pod["Score - Preliminary_round"].copy()
    g = df_scorecard_pod.groupby("Original_feature_name")["Score - Final"]
    multi = df_scorecard_pod["Original_feature_name"].map(g.size()) > 1
    for agg, target in (("max", max_score), ("min", min_score)):
        need = int(target - getattr(g, agg)().sum())
        is_ext = df_scorecard_pod["Score - Final"] == df_scorecard_pod["Original_feature_name"].map(getattr(g, agg)())
        # 모자라면 내림 오차가 큰 범주를 +1, 넘치면 올림 오차가 큰 범주를 -1
        step = 1 if need > 0 else -1
        cand = df_scorecard_pod[is_ext & multi].sort_values("diff", ascending=(step < 0))
        for idx in cand.groupby("Original_feature_name").head(1).index[:abs(need)]:
            df_scorecard_pod.loc[idx, "Score - Final"] += step
            print(f"보정 {step:+d} :", df_scorecard_pod.loc[idx, "Feature_name"])
    print(df_scorecard_pod.groupby("Original_feature_name")["Score - Final"].agg(["max", "min"]).sum())
    df_scorecard_pod.to_csv(OUT / "8_scorecard.csv", index=False)
    return df_scorecard_pod


def apply_scorecard(woe_transform, df_scorecard_pod, X_test_dummy, y_test):
    X_test_woe_transformed_scoring = woe_transform.fit_transform(X_test_dummy)
    X_test_woe_transformed_scoring.insert(loc=0, column="Intercept", value=1)
    X_test_woe_transformed_scoring = X_test_woe_transformed_scoring.reindex(
        df_scorecard_pod["Feature_name"], axis=1, fill_value=0)
    X_test_woe_transformed_scoring["Score_Calculation"] = np.dot(
        X_test_woe_transformed_scoring, np.array(df_scorecard_pod["Score - Final"]).reshape(-1, 1))
    X_test_woe_transformed_scoring["y_test"] = y_test.to_numpy()
    print(X_test_woe_transformed_scoring["Score_Calculation"].sort_values())

    # 신용평점모형 평가: 우량 고객과 불량 고객의 신용평점 분포에 대한 KS 검정
    good = X_test_woe_transformed_scoring.loc[X_test_woe_transformed_scoring.y_test == 1, "Score_Calculation"]
    bad = X_test_woe_transformed_scoring.loc[X_test_woe_transformed_scoring.y_test == 0, "Score_Calculation"]
    ks = ks_2samp(good, bad)
    print("KS statistic", ks.statistic, "p-value", ks.pvalue)
    for s, name in ((good, "Good"), (bad, "Bad")):
        v = np.sort(s)
        plt.plot(v, np.arange(1, len(v) + 1) / len(v), label=name)
    plt.legend()
    plt.title("Cumulative distribution of credit score")
    save("8_ks_cdf.png")
    return X_test_woe_transformed_scoring, ks.statistic


# ════════════════════════════════════════════ 9. 대출 승인 기준 설정
def set_cutoff(y_test_proba, roc):
    fpr, tpr, thre_roc = roc
    # Youden's J statistic
    J = tpr - fpr
    ix = np.argmax(J)
    best_thresh = thre_roc[ix]
    print("best threshold", best_thresh)

    y_test_proba["y_test_class_predicted"] = y_test_proba["y_hat_test_proba"].map(lambda x: 1 if x >= best_thresh else 0)
    print(pd.crosstab(y_test_proba["y_test_class_actual"], y_test_proba["y_test_class_predicted"], normalize="index"))
    print("recall", recall_score(y_test_proba["y_test_class_actual"], y_test_proba["y_test_class_predicted"]))
    print("precision", precision_score(y_test_proba["y_test_class_actual"], y_test_proba["y_test_class_predicted"]))
    print("f1", f1_score(y_test_proba["y_test_class_actual"], y_test_proba["y_test_class_predicted"]))
    # (임계값을 test 데이터로 정했으므로 data leakage 이슈가 있다. 추후 보완 필요)

    # threshold를 로짓으로 바꾼 뒤 POD 방식과 같은 방법으로 점수 변환
    df_cutoffs = pd.DataFrame(thre_roc, columns=["thresholds"])
    with np.errstate(divide="ignore", invalid="ignore"):
        logit = np.log(df_cutoffs["thresholds"] / (1 - df_cutoffs["thresholds"]))
    logit = logit.replace([np.inf, -np.inf], np.nan)
    logit_2 = logit - logit.min()
    df_cutoffs["score"] = logit_2 * 20 / np.log(2)

    # 0점과 1000점의 범위로 표준화
    min_score = df_cutoffs["score"].min()
    max_score = df_cutoffs["score"].max()
    df_cutoffs["Score - Final"] = (df_cutoffs["score"] - min_score) / (max_score - min_score) * 1000

    # 파라미터 p보다 큰 경우의 수를 반환하는 n_approved 함수 생성
    def n_approved(p):
        return (y_test_proba["y_hat_test_proba"] >= p).sum()

    df_cutoffs["n_approved"] = df_cutoffs["thresholds"].map(n_approved)
    df_cutoffs["n_rejected"] = y_test_proba.shape[0] - df_cutoffs["n_approved"]
    df_cutoffs["approval_rate"] = df_cutoffs["n_approved"] / y_test_proba.shape[0]
    df_cutoffs["rejection_rate"] = 1 - df_cutoffs["approval_rate"]
    df_cutoffs.to_csv(OUT / "9_cutoffs.csv", index=False)

    best = df_cutoffs.loc[df_cutoffs["thresholds"] >= best_thresh, :].tail(1)
    print(best)
    return best


def main(src, out):
    global OUT
    OUT = Path(out)
    OUT.mkdir(parents=True, exist_ok=True)

    loan_data_2 = define_good_bad(load_data(demo_data() if src == "--demo" else src))

    # 우/불량 대출의 비율을 유지하면서 데이터를 8:2로 분리
    X = loan_data_2.drop(columns="good_bad")
    y = loan_data_2.good_bad
    print(y.value_counts(normalize=True))
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    # 전처리 기준은 학습 데이터로만 세우고, 시험 데이터에는 같은 기준을 적용한다
    preprocess(X_train)
    drop_column_lst = select_variables(X_train, y_train)
    col_to_drop(X_train, drop_column_lst)
    preprocess(X_test)
    col_to_drop(X_test, drop_column_lst)

    # 명목형 변수 더미변수화 (시험 데이터는 학습 데이터의 더미변수에 맞춰 reindex)
    X_train_dummy = pd.get_dummies(X_train, prefix_sep=":", dtype="int64")
    X_test_dummy = pd.get_dummies(X_test, prefix_sep=":", dtype="int64").reindex(
        labels=X_train_dummy.columns, axis=1, fill_value=0)

    # 전처리 대상 데이터프레임 복제
    X_train_prepr, y_train_prepr = X_train.copy(), y_train.copy()
    fine_classing(X_train_prepr, y_train_prepr)
    coarse_classing(X_train_prepr, y_train_prepr)

    pipeline, woe_transform, summary_table, y_test_proba, roc = pd_modeling(X_train_dummy, y_train, X_test_dummy, y_test)
    df_scorecard_pod = make_scorecard(summary_table)
    apply_scorecard(woe_transform, df_scorecard_pod, X_test_dummy, y_test)
    set_cutoff(y_test_proba, roc)


def demo_data(n=20000, seed=42):
    """실제 데이터 없이 전체 흐름이 돌아가는지만 확인하는 가짜 데이터."""
    r = np.random.default_rng(seed)
    g = r.choice(list("ABCDEFG"), n, p=[.18, .28, .26, .15, .08, .04, .01])
    risk = pd.Series(g).map(dict(zip("ABCDEFG", range(7)))).to_numpy()
    bad = r.random(n) < 0.004 * np.exp(0.55 * risk)
    purposes = ["credit_card", "renewable_energy", "small_business", "moving", "house", "medical",
                "major_purchase", "other", "debt_consolidation", "vacation", "home_improvement", "car",
                "wedding", "educational"]

    def month(lo, hi, origin="2014-01-01"):
        return pd.to_datetime(r.integers(lo, hi, n) * 30, unit="D", origin=origin).strftime("%b-%y")

    amnt = r.integers(1000, 35000, n).astype(float)
    pymnt = r.gamma(2, 6000, n) * np.where(bad, 0.5, 1)
    return pd.DataFrame({
        "id": range(n), "member_id": range(n), "loan_amnt": amnt, "funded_amnt": amnt, "funded_amnt_inv": amnt,
        "term": np.where(r.random(n) < 0.25 + 0.2 * bad, " 60 months", " 36 months"),
        "int_rate": np.round(6 + 3.2 * risk + r.normal(0, 1.5, n), 2),
        "installment": r.gamma(3, 150, n), "grade": g, "sub_grade": [x + "1" for x in g],
        "emp_title": "x", "emp_length": r.choice(["< 1 year", "3 years", "10+ years", None], n),
        "home_ownership": r.choice(["RENT", "OWN", "MORTGAGE"], n),
        "annual_inc": r.lognormal(11 - 0.3 * bad, 0.5, n),
        "verification_status": np.where(r.random(n) < 0.3 + 0.3 * bad, "Verified", r.choice(["Source Verified", "Not Verified"], n)),
        "issue_d": month(0 + 3 * bad, 12),
        "loan_status": np.where(bad, r.choice(["Charged Off", "Late (31-120 days)", "Default"], n),
                                r.choice(["Current", "Fully Paid"], n)),
        "pymnt_plan": "n", "url": "u", "desc": None, "purpose": np.where(r.random(n) < 0.3 * bad, "small_business", r.choice(purposes, n)), "title": "t",
        "zip_code": "000xx", "addr_state": r.choice(["CA", "NY", "TX"], n), "dti": r.gamma(4 + 1.5 * bad, 4.5, n),
        "delinq_2yrs": r.poisson(0.3, n), "earliest_cr_line": month(0 + 60 * bad, 480, "1975-01-01"),
        "inq_last_6mths": r.poisson(0.7 + 0.8 * bad, n), "open_acc": r.poisson(11, n), "pub_rec": r.poisson(0.2, n),
        "initial_list_status": np.where(r.random(n) < 0.4 + 0.3 * bad, "f", "w"), "out_prncp": r.gamma(2, 3000, n),
        "total_pymnt": pymnt, "total_pymnt_inv": pymnt, "total_rec_prncp": pymnt * 0.8,
        "recoveries": 0.0, "collection_recovery_fee": 0.0,
        "last_pymnt_d": month(12 - 4 * bad, 20), "next_pymnt_d": month(20, 21), "last_credit_pull_d": month(12, 20),
        "policy_code": 1, "application_type": "INDIVIDUAL",
    })


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
