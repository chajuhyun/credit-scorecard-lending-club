<div align="center">

# 머신러닝 기반 개인신용평가 모형과 신용평점표 개발

**대출 신청자의 부도 확률을 추정하고, 0~1000점 신용평점표와 대출 승인 기준 점수까지 만든다**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

단국대학교 수학과 캡스톤디자인 2 · 개인 연구 · 2026.06

</div>

## 누구를 위한 모형인가

**금융기관의 대출 심사 담당자**는 대출 신청자를 승인할지 판단해야 하고, 그 판단을 고객과 감독 당국에 설명할 수 있어야 해요. 그래서 예측력만 높은 블랙박스 대신, **구간별 점수를 더하면 신용점수가 나오는 신용평점표(Score Card)**를 만들고 대출 승인 기준 점수까지 정했어요.

## 한눈에 보기

| | |
|---|---|
| 데이터 | Kaggle에 공개된 Lending Club 2015년 대출 데이터 (421,094건 × 74개 변수, 날짜는 `Sep-15` 형식, 상환 기록은 2016년 1월까지) |
| 우불량 정의 | 은행업감독규정과 바젤Ⅲ 부도 기준을 참고해 30일 이상 장기연체·면책·부도를 불량으로 분류 (불량 1.9%) |
| 변수 선별 | 카이제곱 검정, KS 정규성 검정 → Mann-Whitney U 검정, 상관 0.8 이상 변수 제거 → **74개 중 13개** |
| 구간화 | Fine Classing(WoE·IV, 20구간) → Coarse Classing(GB Index, 5구간 이하) |
| 모형 | 로지스틱 회귀 (`class_weight="balanced"`로 불균형 보정) |
| 평점 | POD = 20 방식 → 0~1000점 보정 |
| 승인 기준 | Youden's J 통계량으로 최적 임계값 → 점수로 변환 |

## 결과 (논문 기준)

| 지표 | 값 |
|---|---|
| 5-fold CV AUROC | **0.928** ± 0.005 |
| 시험 데이터 AUROC | 0.927 |
| 불량 고객 Recall | 79.4% |
| KS 통계량 | **0.690** ("경이로운" 수준, 김민정 2003 기준) |
| 대출 승인 기준 | **358.5점** (승인율 92.0%, F1 0.963) |

불량 고객의 약 80%는 400점 이하, 우량 고객의 약 80%는 500~600점에 분포해서 두 집단이 뚜렷하게 나뉘었어요.

## 스스로 짚은 한계

- **Data leakage**: 승인 기준 임계값을 시험 데이터로 정했어요. Train / Validation / Test로 나눠 검증 데이터에서 정해야 해요.
- **Coarse Classing의 주관성**: GB Index를 썼지만 구간을 합칠지는 여전히 분석자가 판단했어요. 의사결정나무 기반 자동 구간화로 보완할 수 있어요.
- **IV가 지나치게 높은 변수**: `mths_since_last_pymnt_d`(IV 4.23)는 대출 상태와 직접 연결된 변수일 수 있어서, 실제 심사 시점에 쓸 수 있는지 다시 봐야 해요.
- **점수 표준화**: 선형 Min-Max 대신 분포를 고려한 변환을 검토할 수 있어요.

## 코드 (`credit_scorecard.py`)

실습 과정을 정리해 둔 글에 실린 코드 캡처(변수명, `woe_discrete`, `GBIndex`, `WoE_Binning` 클래스 등)를 그대로 옮겨 9단계를 하나의 스크립트로 묶었어요.

| 단계 | 함수 | 출력 |
|---|---|---|
| 1~3. 입수, 우불량 정의, 분리·전처리 | `load_data`, `define_good_bad`, `loan_term_convert`, `emp_length_convert`, `date_columns` | 결측 80% 이상 열 삭제, 2020-08-01 기준 경과월 |
| 4. 변수 선별 | `select_variables`, `col_to_drop` | `4_corr_heatmap.png` (카이제곱·KS·Mann-Whitney 결과는 콘솔) |
| 5. Fine Classing | `woe_discrete`, `woe_ordered_continuous`, `plot_by_woe` | `5_IV.csv`, `5_woe/` |
| 6. Coarse Classing | `GBIndex`, `WoE_Binning` | `6_coarse_GBIndex.csv` |
| 7. PD 모델링 | `pd_modeling` (Pipeline + RepeatedStratifiedKFold 5×3) | `7_metrics.csv`, `7_confusion_matrix.csv`, `7_roc.png` |
| 8. 신용평점표 | `make_scorecard`, `apply_scorecard` | `8_scorecard.csv`, `8_ks_cdf.png` |
| 9. 대출 승인 기준 | `set_cutoff` (Youden's J, `n_approved`) | `9_cutoffs.csv` |

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn

# Kaggle에서 받은 Lending Club 2015 데이터로 실행
python credit_scorecard.py loan_2015.csv results

# 데이터 없이 전체 흐름만 점검 (가짜 데이터)
python credit_scorecard.py --demo results_demo
```

데이터는 용량과 라이선스 때문에 레포에 넣지 않았어요. `--demo`는 실제 데이터와 같은 열 구조의 가짜 데이터로 전체 흐름이 끝까지 돌아가는지만 확인해요.

## 📄 자료

| 파일 | 내용 |
|---|---|
| [논문_개인신용평가_모형_개발.pdf](docs/논문_개인신용평가_모형_개발.pdf) | 캡스톤디자인 2 논문 (학번은 가렸어요) |
| [포스터.pdf](docs/포스터.pdf) | 캡스톤 포스터 |
| [모델링_실습과정.pdf](docs/모델링_실습과정.pdf) | 코드 캡처와 함께 9단계를 정리한 실습 과정 글 |

## 참고문헌

- Siddiqi, N. (2006). *Credit Risk Scorecards*. Wiley.
- 김민정 (2003). 『신용평점의 이해와 활용』. 이파로스.
- 하태경 외 (2012). 고객 세그먼트별 리스크 관리를 위한 신용평점모형 개발에 관한 연구. 응용통계연구, 25(6).
- Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer*, 3(1).
