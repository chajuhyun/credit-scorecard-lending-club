"""개인신용평가 모형과 신용평점표(Score Card) 개발

Lending Club 2015 대출 데이터로 9단계를 진행한다.
  1. 데이터 입수·탐색        2. 우불량 정의            3. 데이터 분리·전처리
  4. 상관성 검토·변수 선별    5. Fine Classing(WoE/IV)  6. Coarse Classing(GB Index)
  7. PD 모델링(로지스틱 회귀)  8. 신용평점표 제작·적용   9. 대출 승인 기준 설정(Youden's J)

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
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
POD = 20                                   # 점수가 20점 오르면 우량일 오즈가 2배
REF_DATE = pd.Timestamp("2020-08-01")      # 경과 개월 수 계산 기준일
BAD_STATUS = ["Charged Off", "Late (31-120 days)", "Default"]   # 30일 이상 장기연체·면책·부도
DATE_COLS = ["earliest_cr_line", "issue_d", "last_pymnt_d", "last_credit_pull_d"]
# 식별자, grade의 하위 변수, 대출 신청 시점에 알 수 없는 회수·미래 정보
DROP_COLS = ["id", "member_id", "url", "desc", "title", "zip_code", "addr_state", "emp_title",
             "sub_grade", "policy_code", "pymnt_plan", "application_type",
             "recoveries", "collection_recovery_fee", "next_pymnt_d", "total_rec_late_fee",
             "total_rec_prncp", "out_prncp_inv", "total_pymnt_inv", "loan_status"]


# ───────────────────────────── 1~3. 입수, 우불량 정의, 분리·전처리
def load(src):
    df = src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src, low_memory=False)
    print(f"[1] 원본 {df.shape[0]:,}행 × {df.shape[1]}열")
    miss = df.isna().mean()
    df = df.drop(columns=miss[miss >= 0.8].index)            # 결측 80% 이상 열 삭제
    print(f"    결측 80% 이상 {int((miss >= 0.8).sum())}개 열 삭제 → {df.shape[1]}열")
    # 2. 우량=1, 불량=0 (점수가 높을수록 우량이 되도록 우량을 1로 둔다)
    df["good_bad"] = np.where(df["loan_status"].isin(BAD_STATUS), 0, 1)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    print(f"[2] 불량 비율 {1 - df['good_bad'].mean():.2%}, 불필요 변수 제거 후 {df.shape[1]}열")
    return df


def preprocess(X, cap=None):
    """학습 데이터에서 정한 기준(cap)을 시험 데이터에 그대로 적용한다."""
    X = X.copy()
    if "term" in X:
        X["term"] = X["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    if "emp_length" in X:
        s = X["emp_length"].astype(str).str.replace("< 1", "0", regex=False)
        X["emp_length"] = s.str.extract(r"(\d+)")[0].astype(float).fillna(0)
    if "int_rate" in X and not pd.api.types.is_numeric_dtype(X["int_rate"]):
        X["int_rate"] = X["int_rate"].str.rstrip("%").astype(float)
    cap = dict(cap or {})
    for c in DATE_COLS:
        if c not in X:
            continue
        d = pd.to_datetime(X[c], format="%b-%y", errors="coerce")
        if d.isna().all():
            d = pd.to_datetime(X[c], errors="coerce")
        m = (REF_DATE.year - d.dt.year) * 12 + (REF_DATE.month - d.dt.month)
        cap.setdefault(c, m.max())
        # 두 자리 연도라 1960년대가 2060년대로 읽히면 음수가 된다 → 가장 오래된 구간으로 보낸다
        X[f"mths_since_{c}"] = m.where(m >= 0, cap[c])
        X = X.drop(columns=c)
    return X, cap


# ───────────────────────────── 4. 상관성 검토·변수 선별
def screen(X, y, out):
    cat = X.select_dtypes(exclude="number").columns
    num = X.select_dtypes("number").columns
    chi = {c: stats.chi2_contingency(pd.crosstab(X[c], y))[1] for c in cat}
    ks_norm, mwu = {}, {}
    for c in num:
        v = X[c].dropna()
        ks_norm[c] = stats.kstest(stats.zscore(v), "norm")[1] if v.std() > 0 else np.nan
        g, b = X.loc[y == 1, c].dropna(), X.loc[y == 0, c].dropna()
        mwu[c] = stats.mannwhitneyu(g, b)[1] if len(g) and len(b) else np.nan
    pd.Series(chi, name="p_value").sort_values().to_csv(out / "4_chi2_categorical.csv")
    pd.DataFrame({"normality_KS_p": ks_norm, "MannWhitney_p": mwu}).to_csv(out / "4_mannwhitney_numeric.csv")
    corr = X[num].corr()
    high = [(a, b, corr.loc[a, b]) for a, b in combinations(num, 2) if abs(corr.loc[a, b]) >= 0.8]
    pd.DataFrame(high, columns=["var1", "var2", "r"]).to_csv(out / "4_high_corr_pairs.csv", index=False)
    print(f"[4] 명목형 유의 {sum(p < .05 for p in chi.values())}/{len(chi)}, "
          f"수치형 유의 {sum(p < .05 for p in mwu.values())}/{len(mwu)}, 상관 0.8 이상 {len(high)}쌍")


# ───────────────────────────── 5. Fine Classing: WoE / IV
def woe_iv(x, y):
    t = pd.crosstab(x, y).reindex(columns=[0, 1], fill_value=0)
    bad, good = t[0] / t[0].sum(), t[1] / t[1].sum()
    t["n"] = t[0] + t[1]
    t["WoE"] = np.log(good / bad)
    t["IV"] = ((good - bad) * t["WoE"]).replace([np.inf, -np.inf], np.nan)
    # GB Index: 정상구성비와 부도구성비 중 큰 쪽을 작은 쪽으로 나눈 값 ×100 (구간 동질성 판단용)
    t["GB_Index"] = np.where(good >= bad, good / bad, bad / good) * 100
    return t, t["IV"].sum()


def fine_classing(X, y, out, bins=20, upper_q=0.99):
    rows = []
    figdir = out / "5_woe_plots"
    figdir.mkdir(exist_ok=True)
    for c in X.columns:
        x = X[c]
        if pd.api.types.is_numeric_dtype(x) and x.nunique() > bins:
            x = pd.cut(x.clip(upper=x.quantile(upper_q)), bins)   # 극단값은 상위 1%에서 자르고 등간격 분할
        t, iv = woe_iv(x, y)
        rows.append((c, iv))
        ax = t["WoE"].plot(marker="o", figsize=(8, 3), title=f"{c}  IV={iv:.3f}")
        ax.set_xticks(range(len(t)), [str(i) for i in t.index], rotation=60, fontsize=7)
        plt.tight_layout()
        plt.savefig(figdir / f"{c}.png", dpi=90)
        plt.close()
    iv = pd.DataFrame(rows, columns=["variable", "IV"]).sort_values("IV", ascending=False)
    iv.to_csv(out / "5_IV.csv", index=False)
    print(f"[5] IV 0.02 이상 변수 {int((iv['IV'] >= .02).sum())}/{len(iv)}개")
    return iv


# ───────────────────────────── 6. Coarse Classing (WoE 단조성·GB Index 검토 후 정한 최종 구간)
CAT_BINS = {
    "grade": {"A": "A", "B": "B", "C": "C~E", "D": "C~E", "E": "C~E", "F": "F", "G": "G"},
    "purpose": {"renewable_energy": "renewable_energy",
                "small_business": "small_business+moving", "moving": "small_business+moving",
                "house": "house+medical", "medical": "house+medical",
                "major_purchase": "major_purchase+other", "other": "major_purchase+other",
                "debt_consolidation": "debt_consolidation+etc", "vacation": "debt_consolidation+etc",
                "home_improvement": "debt_consolidation+etc", "car": "debt_consolidation+etc",
                "credit_card": "credit_card"},          # wedding, educational은 관측치가 거의 없어 제외
    "verification_status": None,                         # 범주가 적어 그대로 사용
    "initial_list_status": None,
}
NUM_BINS = {
    "term": [36.5],
    "int_rate": [10.054, 14.788, 19.522, 24.256],
    "annual_inc": [42187.5, 84375, 126562.5, 168750],
    "dti": [16.25, 28.43],
    "total_pymnt": [6037.62, 9935.87, 13845.12],
    "inq_last_6mths": [1.5, 2.5, 3.5],
    "mths_since_earliest_cr_line": [198.2, 303.4, 408.6, 513.8],
    "mths_since_issue_d": [58.2, 60.4, 62.6, 64.8],
    "mths_since_last_pymnt_d": [57.4, 59.8, 62.2, 64.6],
}
FEATURES = list(CAT_BINS) + list(NUM_BINS)


class CoarseBinner(BaseEstimator, TransformerMixin):
    """최종 구간을 더미변수로 바꾼다. 변수마다 불량률이 가장 높은 구간(fit에서 결정)을 기준 범주로 뺀다.
    제외한 범주(wedding 등)는 더미가 모두 0이 되어 기준 범주와 같은 0 가중치를 받는다."""

    @staticmethod
    def labels(X):
        L = pd.DataFrame(index=X.index)
        for c, m in CAT_BINS.items():
            L[c] = X[c].astype(str) if m is None else X[c].map(m)
        for c, edges in NUM_BINS.items():
            L[c] = pd.cut(X[c], [-np.inf, *edges, np.inf]).astype(str).replace("nan", np.nan)
        return L

    def fit(self, X, y):
        L = self.labels(X)
        y = pd.Series(np.asarray(y), index=X.index)
        self.ref_ = {c: y.groupby(L[c]).mean().idxmin() for c in L}
        self.columns_ = [f"{c}:{v}" for c in L for v in sorted(L[c].dropna().unique()) if v != self.ref_[c]]
        return self

    def transform(self, X):
        L = self.labels(X)
        D = pd.DataFrame({col: (L[col.split(":")[0]] == col.split(":", 1)[1]).astype(int)
                          for col in self.columns_}, index=X.index)
        return D


def coarse_report(X, y, out):
    L = CoarseBinner.labels(X)
    tabs = []
    for c in L:
        t, iv = woe_iv(L[c].fillna("excluded"), y)
        tabs.append(t.assign(variable=c, variable_IV=iv).reset_index(names="bin"))
    pd.concat(tabs).to_csv(out / "6_coarse_woe_gbindex.csv", index=False)


# ───────────────────────────── 7. PD 모델링
def pd_model(X_tr, y_tr, X_te, y_te, out):
    pipe = Pipeline([("bin", CoarseBinner()),
                     ("lr", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    auc = cross_val_score(pipe, X_tr, y_tr, scoring="roc_auc",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    print(f"[7] 5-fold CV AUROC {auc.mean():.4f} ± {auc.std():.4f}")
    pipe.fit(X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]
    pred = (p > 0.5).astype(int)
    cm = confusion_matrix(y_te, pred, labels=[0, 1])
    m = {"accuracy": accuracy_score(y_te, pred), "recall": recall_score(y_te, pred),
         "precision": precision_score(y_te, pred), "f1": f1_score(y_te, pred),
         "auroc": roc_auc_score(y_te, p), "bad_recall": cm[0, 0] / cm[0].sum()}
    pd.Series(m).to_csv(out / "7_test_metrics.csv")
    pd.DataFrame(cm, index=["actual_bad", "actual_good"],
                 columns=["pred_bad", "pred_good"]).to_csv(out / "7_confusion_matrix.csv")
    print("    시험 " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
    return pipe, p


# ───────────────────────────── 8. 신용평점표
def scorecard(pipe, out):
    binner, lr = pipe.named_steps["bin"], pipe.named_steps["lr"]
    coef = pd.Series(lr.coef_[0], index=binner.columns_)
    ref = pd.Series(0.0, index=[f"{c}:{v}" for c, v in binner.ref_.items()])   # 기준 범주는 계수 0
    sc = pd.concat([coef, ref]).rename("coef").to_frame()
    sc["variable"] = sc.index.str.split(":").str[0]
    m = sc["coef"].min()
    # POD 공식: 평점 = (계수 - 최소 계수) × POD / ln2
    sc["raw"] = (sc["coef"] - m) * POD / np.log(2)
    lo, hi = sc.groupby("variable")["raw"].min(), sc.groupby("variable")["raw"].max()
    k = 1000 / (hi.sum() - lo.sum())
    # 가장 불량한 조건을 모두 만족하면 0점, 가장 우량하면 1000점이 되도록 변수별로 이동·축소
    sc["score"] = (sc["raw"] - sc["variable"].map(lo)) * k
    # ponytail: 반올림 합계가 0~1000에서 1~2점 어긋날 수 있다. 발표용 평점표는 오차가 가장 작은 구간을 손으로 맞췄다.
    sc["score_round"] = sc["score"].round()
    sc.sort_values(["variable", "score"]).to_csv(out / "8_scorecard.csv")
    print(f"[8] 평점표 {len(sc)}개 구간 (0 ~ 1000점)")
    params = {"k": k, "lo_sum": lo.sum(), "m": m, "n_var": len(lo), "intercept": lr.intercept_[0]}
    return sc, params


def apply_score(pipe, sc, X):
    """평점표에서 고객마다 변수별 구간 점수를 찾아 더한다."""
    binner = pipe.named_steps["bin"]
    L = binner.labels(X)
    total = pd.Series(0.0, index=X.index)
    for c in L:
        lab = L[c].where(L[c].isin(sc.index[sc["variable"] == c].str.split(":", n=1).str[1]), binner.ref_[c])
        total += (c + ":" + lab).map(sc["score"])
    return total


def ks_eval(score, y, out):
    ks = stats.ks_2samp(score[y == 1], score[y == 0])
    plt.figure(figsize=(6, 4))
    for lab, name in [(1, "Good"), (0, "Bad")]:
        v = np.sort(score[y == lab])
        plt.plot(v, np.arange(1, len(v) + 1) / len(v), label=name)
    plt.xlabel("credit score"); plt.ylabel("cumulative share"); plt.legend()
    plt.title(f"KS = {ks.statistic:.3f}")
    plt.tight_layout(); plt.savefig(out / "8_ks_cdf.png", dpi=110); plt.close()
    print(f"    KS 통계량 {ks.statistic:.4f} (p={ks.pvalue:.2g})")
    return ks.statistic


# ───────────────────────────── 9. 대출 승인 기준
def cutoff(p, y, prm, score, out):
    fpr, tpr, thr = roc_curve(y, p)
    i = np.argmax(tpr - fpr)                       # Youden's J = TPR - FPR 최대
    t = thr[i]
    # 고객 점수 = k × (POD/ln2 × (Σ계수 - 변수수 × 최소계수) - Σ변수별 최소 raw)
    # Σ계수 = 로짓 - 절편 이므로, 확률 기준 t를 같은 식에 넣으면 점수 기준이 된다
    logit = np.log(t / (1 - t))
    cut = prm["k"] * (POD / np.log(2) * (logit - prm["intercept"] - prm["n_var"] * prm["m"]) - prm["lo_sum"])
    approved = score >= cut
    res = {"threshold_prob": t, "cutoff_score": cut, "approval_rate": approved.mean(),
           "recall": recall_score(y, approved), "precision": precision_score(y, approved),
           "f1": f1_score(y, approved)}
    pd.Series(res).to_csv(out / "9_approval_cutoff.csv")
    print(f"[9] Youden J 최적 확률 {t:.4f} → 승인 기준 {cut:.1f}점, 승인율 {approved.mean():.1%}")
    print("    ※ 임계값을 시험 데이터로 정했으므로 data leakage가 있다. 검증 데이터를 따로 두는 것이 맞다.")
    return res


# ───────────────────────────── 실행
def demo_data(n=20000, seed=SEED):
    """실제 데이터 없이 전체 흐름이 돌아가는지만 확인하는 가짜 데이터."""
    r = np.random.default_rng(seed)
    g = r.choice(list("ABCDEFG"), n, p=[.18, .28, .26, .15, .08, .04, .01])
    risk = pd.Series(g).map(dict(zip("ABCDEFG", range(7)))).to_numpy()
    bad = r.random(n) < 0.004 * np.exp(0.55 * risk)

    def month(lo, hi, origin="2014-01-01"):
        return pd.to_datetime(r.integers(lo, hi, n) * 30, unit="D", origin=origin).strftime("%b-%y")

    return pd.DataFrame({
        "id": range(n), "grade": g, "sub_grade": [x + "1" for x in g],
        "loan_status": np.where(bad, r.choice(BAD_STATUS, n), r.choice(["Current", "Fully Paid"], n)),
        "purpose": r.choice(list(CAT_BINS["purpose"]) + ["wedding"], n),
        "verification_status": r.choice(["Verified", "Source Verified", "Not Verified"], n),
        "initial_list_status": r.choice(["f", "w"], n),
        "term": r.choice([" 36 months", " 60 months"], n),
        "emp_length": r.choice(["< 1 year", "3 years", "10+ years", "n/a"], n),
        "int_rate": np.round(6 + 3.2 * risk + r.normal(0, 1.5, n), 2),
        "annual_inc": r.lognormal(11, 0.5, n), "dti": r.gamma(4, 4.5, n),
        "total_pymnt": r.gamma(2, 6000, n) * np.where(bad, 0.5, 1),
        "inq_last_6mths": r.poisson(0.7 + 0.8 * bad, n),
        "installment": r.gamma(3, 150, n),
        "earliest_cr_line": month(0, 480, "1975-01-01"),
        "issue_d": month(0, 12), "last_pymnt_d": month(12, 20), "last_credit_pull_d": month(12, 20),
        "desc": None,
    })


def main(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(demo_data() if src == "--demo" else src)
    X, y = df.drop(columns="good_bad"), df["good_bad"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, cap = preprocess(X_tr)
    X_te, _ = preprocess(X_te, cap)
    print(f"[3] 학습 {len(X_tr):,} / 시험 {len(X_te):,}, 설명변수 {X_tr.shape[1]}개")
    screen(X_tr, y_tr, out)
    fine_classing(X_tr, y_tr, out)
    coarse_report(X_tr[FEATURES], y_tr, out)
    pipe, p = pd_model(X_tr[FEATURES], y_tr, X_te[FEATURES], y_te, out)
    sc, prm = scorecard(pipe, out)
    score = apply_score(pipe, sc, X_te[FEATURES]).to_numpy()
    # 점검: 평점표로 더한 점수와 로짓을 식으로 바꾼 점수가 같아야 4단계 cutoff 변환이 맞다
    logit = pipe.named_steps["lr"].decision_function(pipe.named_steps["bin"].transform(X_te[FEATURES]))
    via_formula = prm["k"] * (POD / np.log(2) * (logit - prm["intercept"] - prm["n_var"] * prm["m"]) - prm["lo_sum"])
    assert np.allclose(score, via_formula), "평점표 점수와 로짓 변환 점수가 다르다"
    assert score.min() >= -1e-6 and score.max() <= 1000 + 1e-6
    ks_eval(score, y_te.to_numpy(), out)
    cutoff(p, y_te.to_numpy(), prm, score, out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
