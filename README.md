# Cervical Cancer Risk Analytics & Biopsy Classification

[![Live Dashboard](https://img.shields.io/badge/Looker%20Studio-Live%20Dashboard-4285F4?style=for-the-badge&logo=looker&logoColor=white)](https://lookerstudio.google.com/reporting/c6404e04-f2cd-4185-ba95-4f1be00b59a9/page/AscDG)
[![Python](https://img.shields.io/badge/Python-Scikit--Learn%20%7C%20Imbalanced--Learn-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Best Model](https://img.shields.io/badge/Best%20Model-CART%20(86.63%25%20Acc%20%7C%200.692%20AUC)-10B981?style=for-the-badge)](#model-benchmark-results-held-out-test-set)

End-to-end **clinical risk analytics** (2-page **Google Looker Studio** dashboard) and **zero-leakage binary classification pipeline** predicting cervical cancer **`Biopsy`** outcomes on the UCI Cervical Cancer Risk Factors dataset (**858 patients × 36 attributes**).

- **Interactive Dashboard (Google Looker Studio):** [**Open 2-Page Clinical Risk Dashboard**](https://lookerstudio.google.com/reporting/c6404e04-f2cd-4185-ba95-4f1be00b59a9/page/AscDG)
- **Full Audit & Methodology Report:** [`docs/AUDIT_REPORT.md`](./docs/AUDIT_REPORT.md)

<picture>
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/dzakysaswitra/cervical-cancer-risk-analytics/main/assets/cervical_pipeline_light.svg" />
  <picture>
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/dzakysaswitra/cervical-cancer-risk-analytics/main/assets/cervical_pipeline_light.svg" />
  <img src="./assets/cervical_pipeline.svg" alt="Zero-Leakage Biopsy Classification Pipeline" />
</picture>
</picture>

---

## Clinical Problem & Severe Class Imbalance

Only **55 of 858 patients (`6.41%`)** tested positive on `Biopsy`, creating a severe **`14.60 : 1`** class imbalance (`803` negative vs `55` positive). Standard accuracy-driven pipelines fail under this regime unless data leakage, structural missingness, and resampling are tightly controlled.

![Target Class Imbalance](./assets/fig1_target_imbalance.png)

---

## Looker Studio Dashboard Insights (2 Pages)

Built on the cleaned **858-patient** clinical cohort (`data/cervical_cancer_looker_studio.csv`):

- **Page 1 — Demographics & Lifestyle Risk Profile**:
  - Interactive cohort filters (`Age Group`, `Hormonal KB Duration`, `Smoking Status`, `Biopsy Outcome`) with live KPI cards (`858` patients, mean age `26.8 yrs`, `6.41%` positive rate).
  - Patients using **hormonal contraceptives for `> 5 years`** exhibit an **`11.40%` positive Biopsy rate** — nearly double the `6.27%` rate among `1–5 year` users.
  - **Smokers** show an elevated positive Biopsy rate (`8.13%`) compared to non-smokers (`6.09%`).
- **Page 2 — Clinical History & 4 Screening Tests Concordance**:
  - Compares STD history, prior diagnoses (`Dx`), and concordance across screening procedures (`Hinselmann`, `Schiller`, `Citology`, `Biopsy`) to isolate high-risk patient profiles.

---

## Zero-Leakage Audit & Feature Engineering (`36 → 18` Predictors)

Before train-test splitting, a formal statistical & clinical audit eliminated **17 problematic columns**:

| Pruning Criterion | Count | Eliminated Features |
| :--- | :---: | :--- |
| **Extreme Structural Missingness (`> 90%`)** | 2 | `STDs: Time since first diagnosis` (91.72%), `STDs: Time since last diagnosis` (91.72%) |
| **Zero Variance (`σ² = 0`)** | 2 | `STDs:cervical condylomatosis`, `STDs:AIDS` |
| **Quasi-Constant (`< 0.6%` positive)** | 6 | `pelvic inflammatory disease`, `genital herpes`, `molluscum contagiosum`, `Hepatitis B`, `Hepatitis C`, `Dx:CIN` |
| **Target Proxy Leakage** | 3 | `Hinselmann`, `Schiller`, `Citology` (parallel diagnostic exams — excluded to prevent label leakage) |
| **Multicollinear / Redundant** | 4 | `STDs (number)`, `STDs:vulvo-perineal condylomatosis`, `Dx:HPV`, `STDs: Number of diagnosis` |

- **Strict Isolation**: Stratified `80:20` split (`686` train / `172` held-out test preserving `6.41%` positive prevalence). All imputation, scaling, and resampling (`RandomOverSampler`, selected over `SMOTENC` and no resampling via CV Recall `0.4435` & CV F1 `0.1464`) were fitted strictly inside training folds.

![Missing Value Audit](./assets/fig2_missing_value_audit.png)

---

## Model Benchmark Results (Held-Out Test Set, `n = 172`)

Three distinct classifier families — **Gaussian Naive-Bayes**, **CART Decision Tree**, and **Linear SVM** — were tuned strictly on training cross-validation (`PR-AUC`) and evaluated once on the locked test set:

| Model | Accuracy | Precision (Pos) | Recall (Pos) | F1-Score (Pos) | F1-Score (Macro) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree (CART)** *(Best)* | **86.63%** | **22.73%** | **45.45%** | **0.3030** | **0.6145** | **0.6920** |
| Support Vector Machine (Linear) | 79.65% | 10.00% | 27.27% | 0.1463 | 0.5154 | 0.6019 |
| Gaussian Naive-Bayes | 77.91% | 9.09% | 27.27% | 0.1364 | 0.5048 | 0.6053 |

![Model Evaluation Comparison](./assets/fig5_model_evaluation.png)

### Top Clinical Risk Predictors (CART Gini Importance)

1. `Hormonal Contraceptives (years)` — **0.2479**
2. `STDs` — **0.2236**
3. `Age` — **0.2122**
4. `Dx` (prior clinical diagnosis) — **0.2019**
5. `IUD (years)` — **0.0460**

![CART Gini Feature Importance](./assets/fig6_gini_feature_importance.png)

<details>
<summary><strong>View Tuned CART Decision Tree & Feature Distributions</strong></summary>

![CART Decision Tree](./assets/fig4_cart_decision_tree.png)
![Feature Distributions](./assets/fig3_feature_distributions.png)

</details>

---

## Repository Structure

```text
cervical-cancer-risk-analytics/
├── assets/
│   ├── fig1_target_imbalance.png
│   ├── fig2_missing_value_audit.png
│   ├── fig3_feature_distributions.png
│   ├── fig4_cart_decision_tree.png
│   ├── fig5_model_evaluation.png
│   └── fig6_gini_feature_importance.png
├── data/
│   ├── risk_factors_cervical_cancer.csv
│   └── cervical_cancer_looker_studio.csv
├── docs/
│   └── AUDIT_REPORT.md
├── notebooks/
│   └── cervical_cancer_classification.ipynb
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/cervical_cancer_classification.ipynb
```
