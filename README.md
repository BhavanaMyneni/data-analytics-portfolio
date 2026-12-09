# Data Analytics & Applied ML — Portfolio Reconstructions

Independent, freshly generated portfolio implementations based on the project descriptions in Bhavana Myneni's resume. **These are not the original coursework notebooks.** All generated datasets and newly measured metrics are separate from resume-reported results. Synthetic data demonstrates workflows, not real-world performance. Two optional deep learning branches and statistical packages are included but have not been executed in the base environment.

## Quick start

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python portfolio.py all
python portfolio.py crime
```

Optional: install requirements-optional.txt for Keras RNN/BiRNN/LSTM/GRU, ARIMA, PyTorch CNN/FCNN and XGBoost implementations. These may require a compatible Python version and platform. The default scikit-learn baselines work without these libraries.

## Projects and input schemas

All commands use deterministic synthetic data except public scikit-learn benchmark datasets. Pass `--csv path/to/file.csv` for listed CSV-capable projects; input files must follow each schema. Set `--output path` to customize outputs. No external dataset downloads or credentials are necessary.

| Project argument | Implementation | Optional CSV columns |
| --- | --- | --- |
| housing | Monthly panel, log ZHVI, price/rent, absorption, lags, Ridge, chronological holdouts | date, metro, zhvi, rent, inventory, sales; spans 2018–2026 |
| admissions | Median imputation, standardized OLS/Ridge/Lasso, PCA regression | enrollment + numeric predictors |
| crime | Seasonal naive, Ridge time-series CV, RF; optional Keras sequence models and ARIMA | date, count; complete consecutive weekly series |
| donor | Logistic/RF/KNN propensity, RF conditional gift model, expected profit selection | donated (0/1), gift (0 for non-donors), numeric predictors |
| mta | SQL deduplication, monthly aggregation, YTD window, Tableau-ready export | date, mode, kpi, actual, target |
| fake-news | TF-IDF unigram/bigram, NB and logistic classifiers | text, label (binary 0/1) |
| chronic | Imputation, scaling, optional PyTorch FCNN and tested MLP fallback | label + numeric predictors |
| deep-learning | Public digits CNN (optional)/MLP; character n-gram classification | Built-in data only |
| applied-ml | Public wine RF/KMeans, optional XGBoost; synthetic epidemiology | Built-in data only |
| titanic | Categorical encoding, imputation, logistic and RF | Sex, Pclass, Age, Fare, Survived |
| payment | Simulated embedding matching and one-time code replay/attempt protection | Built-in mock embeddings only |

Each run exports metrics.json; selected workflows also export PNG plots, predictions or SQL/CSV. The base run was executed successfully with Python, NumPy, pandas, scikit-learn and Matplotlib. Optional neural network branches were not tested here. Run with real source data only after checking schemas, permissions and leakage. Do not use synthetic labels for medical, lending, misinformation or biometric decisions. The payment flow uses mock embeddings and local OTP logic, not actual face recognition, Django deployment or payments.

## Public data candidates for future reproduction

- Housing: Zillow Research ZHVI and ZORI; align metro IDs and monthly reporting.
- Crime: Chicago Data Portal incident records; aggregate dates into consecutive weekly counts.
- MTA: public MTA KPI records; normalize units before aggregation.
- Chronic disease: CDC Chronic Disease Indicators; select a justified target.
- Epidemiology: Our World in Data COVID-19; check reporting changes and definition of case counts.
- Titanic: a permitted Titanic training dataset with the documented columns.

A real-data reproduction requires the source files, their licenses and exact preprocessing definitions. The demo results are not comparable to the resume statistics.

## Verified baseline run results

These are newly calculated demo metrics, not original coursework results.

| Workflow | Demo result |
| --- | --- |
| Housing | Test RMSE $5,523.66 |
| Admissions | Lasso test RMSE 271.00 |
| Crime | Ridge rolling test RMSE 221.78 |
| Donor | Logistic test AUC 0.8227 |
| MTA | 346 input rows cleaned to 336 monthly rows |
| Fake news | Synthetic cue classification F1 1.0; not indicative of real misinformation detection |
| Chronic | MLP test accuracy 88.33% |
| Deep learning | Digits MLP test accuracy 98.22% |
| Applied ML | Public wine RF test accuracy 100% on small holdout |
| Titanic | Logistic test accuracy 73.09% |
| Payment | Mock match, impostor rejection and OTP replay checks passed |

---

## Original coursework case studies (resume-reported, not reproduced)

## 1. Texas Triangle Regional Housing Valuation — Fall 2026 (in progress)

**Question:** How do valuation and market conditions vary across Austin, Dallas–Fort Worth, Houston and San Antonio?

**Data:** Zillow research metrics, 2018–2026; 404 metro-month observations across 10 metrics.

**Approach:** Log-transform ZHVI, engineer price-to-rent ratio, absorption rate and listing friction, construct one- and three-month lags, use VIF to detect multicollinearity. Use 2018–2023 for training, 2024–2025 for validation and 2026 for testing.

| Metro | Reported median ZHVI |
| --- | ---: |
| Austin | $465,000 |
| Dallas–Fort Worth | $342,000 |
| Houston | $298,500 |
| San Antonio | $272,000 |

Reported skewness changed from 0.839 to 0.330 after log transformation. Forecast results remain in progress.

**Limitations:** Changes in market conditions and data revisions can alter performance; lag and scaling operations must respect chronological splits.

## 2. Chicago Weekly Crime Forecasting — Spring 2026

**Question:** Which sequence model best predicts total weekly reported incidents one week ahead?

**Data:** Chicago Data Portal; 8.5M+ incidents from 2001–2026 aggregated to 1,320 weeks.

**Approach:** NumPy recurrent models with manual backpropagation through time and gradient clipping; TensorFlow/Keras models with 32 hidden units, Adam and 50 epochs; ARIMA comparator.

| Model | Reported test RMSE |
| --- | ---: |
| GRU | 277.89 |
| Vanilla RNN | 283.06 |
| LSTM | 283.41 |
| BiRNN | 299.92 |
| ARIMA | 380.73 |

GRU reported MAE 218.60, MAPE 4.72%, and R² 0.7022. LSTM had a lower MAE of 211.06, so the preferred model depends on the error metric.

**Limitations:** Aggregate incident data reflect reporting practices; these results are not individual-risk predictions. Future work should compare seasonal naive baselines and rolling-origin evaluation.

## 3. College Admissions Predictive Modeling — Fall 2026

**Data:** 3,200 U.S. institutions, 19 features; 14 standardized variables used for PCA.

**Approach:** Compare complete-case analysis with median and iterative imputation; use PCA, ordinary least squares, backward and forward selection, Ridge and cross-validated Lasso.

| Model | Reported validation RMSE |
| --- | ---: |
| OLS | 578.82 |
| Backward elimination | 575.97 |
| Forward selection | 596.09 |
| Ridge | 577.55 |
| Lasso | 575.53 |

Three principal components explained 86.14% of variance. Lasso had validation MAE 319.60 and zeroed three redundant features.

**Limitations:** PCA reduces interpretability; imputation, scaling and tuning must be learned within training folds. This predicts enrollment counts, not individual admissions decisions.

## 4. Nonprofit Donor Modeling & Campaign Optimization — Spring 2026

**Data:** 6,002 donor records and 2,007 scoring prospects, 20 features.

**Approach:** One-hot encoding, stratified 60/40 split, training-only standardization; compare donation classification and gift-value regression models. Use estimated campaign costs and gifts to set a profit-based targeting threshold.

| Classification model | Reported AUC |
| --- | ---: |
| Random Forest | 0.9609 |
| Logistic Regression | 0.9197 |
| KNN | 0.9152 |

Random Forest reported 89.38% accuracy. RF gift regression reported R² 0.5849 and MAE $0.93. Coursework reports a 13.79% breakeven threshold; this is a modeled result, not independently verified realized profit.

**Limitations:** Check probability calibration, cost assumptions, subgroup performance and prospective validation before real deployment. Donor-level records are not published.

## 5. NYC MTA Transportation KPI Efficiency — Fall 2025

**Data:** 2008–2021 KPI records with 17 attributes.

**Approach:** BigQuery SQL deduplication with GROUP BY/HAVING; UNION ALL missing-value audits; TRIM, INITCAP and PARSE_DATE cleanup; PARTITION BY windows for YTD anomalies. Tableau visualizations compare actual and target metrics over 14 years.

**Limitation:** KPI units, target definitions and service modes must be checked before aggregating across indicators.

## 6. Fake News Detection & Explainable AI — Fall 2025

**Scope:** Designed a classification pipeline for 20,000 articles with 10 attributes. Planned preprocessing includes tokenization, lemmatization, TF-IDF, word embeddings and SMOTE, with comparisons across classical and neural models and SHAP/LIME explanations.

**Evaluation:** Accuracy, precision, recall, F1, confusion matrix and ROC-AUC. No verified numerical model scores are available in the resume.

**Limitations:** Article source leakage and duplicated content can overstate performance. Explanations are not proof of factual accuracy.

## 7. CDC Chronic Disease Indicators — Spring 2026

Preprocessed encoded records spanning 525 features; the 3,867-row subset was cleaned to 3,184 rows and 473 features. Used median/mode imputation, IQR outlier handling and scaling, then trained PyTorch fully connected networks with Tanh, CrossEntropyLoss and batch size 64.

**Limitation:** Population-level indicators should not be treated as clinical diagnoses. Accuracy and F1 were tracked, but no final values are provided here.

## 8. Deep Learning, Computer Vision & NLP — Spring 2026

- MNIST CNNs and weight sharing on 70,000 images; edge/blur filters and affine augmentation.
- Character-level RNNs, stacked and bidirectional models on 19,774 surnames across 18 languages.
- Keras Transformer with sinusoidal positional encodings and multi-head/masked attention; approximately 2.86M parameters.
- LSTM and GRU sequence-to-sequence experiments; Hugging Face QA, translation, sentiment analysis and text generation.

## 9. Applied ML & Epidemiology Labs — Spring–Fall 2026

Analyzed 594,861 country-date COVID-19 observations with 38 indicators; compared tree models, XGBoost, KNN and Naive Bayes on loan-classification data; used regression and clustering in software, utilities and housing labs. Loan-classification XGBoost reported 98.40% accuracy. Accuracy alone is insufficient for real lending decisions.

## 10. Titanic Survival Prediction

Exploratory analysis, missing-value handling and feature engineering on passenger data, followed by logistic regression, Random Forest and Naive Bayes classification.

## 11. Secure Payment Verification

[Existing Python/OpenCV/Django project](https://github.com/BhavanaMyneni/secure-payment-verification-face-recognition). Facial recognition and OTP authentication prototype; do not publish biometric samples, secrets or real payment data.

## Reproducibility checklist

For each case study, add the original permitted notebook or script, dataset source and license, environment requirements, split definitions, fixed seed where appropriate, evaluation outputs and limitations. Never commit passwords, tokens, personal records or restricted coursework materials.

[Profile](https://github.com/BhavanaMyneni) · [LinkedIn](https://www.linkedin.com/in/bhavana-myneni)
