# Data Classification & Feature Engineering(XGBoost & LightGBM)

This repository is a personal learning and practice archive built to apply **XGBoost**, **LightGBM**, and **Random Forest** inside a leak-free `Scikit-learn` `Pipeline` using a custom `Transformer`.

Using the classic **Titanic** dataset, this project covers exploratory data analysis (EDA), domain-based manual feature engineering, and cross-validation comparisons across regularized tree-based models.

---

## Project Structure

```text
├── model.py            # Custom Scikit-learn Transformer, Pipeline, and model training script
├── titanic_rapor.py    # Standalone Python (standard library only) EDA and survival breakdown report
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

> **Development Note (AI-Human Workflow):** The `titanic_rapor.py` script used to inspect distributions and survival breakdowns was generated with **Google Antigravity IDE (Argon Agent)**. Based on the patterns found in that report, the feature engineering steps, leak-free `Pipeline` structure, and model hyperparameters in `model.py` were designed and written manually.

---

## Feature Engineering

To handle missing values without data leakage and give tree models clearer signals, the custom `TitanicOnIsleme(BaseEstimator, TransformerMixin)` class applies the following steps:

* **Sex × Pclass Interaction (`sex_pclass`):** Combines gender and passenger class into a single ordered feature to capture strong survival differences across cabin classes.
* **Title Extraction (`Title`):** Extracts titles from passenger names (`Mr`, `Mrs`, `Miss`, `Master`, and `Rare`) to capture age and social role signals.
* **Cabin Deck (`Deck`) & Cabin Record (`Cabin`):** Extracts the deck letter (`A-B-C`, `D-E`, `F-G`, `U/T`) from cabin codes alongside a binary indicator for missing cabin records.
* **Ticket Group & Per-Person Fare (`TicketCount`, `KisiBasiFare`):** Counts shared ticket numbers to estimate group size and divides total ticket fare by group count.
* **Family Size & Solo Travel (`FamilySize`, `YalnizMi`):** Calculates total family members aboard (`SibSp + Parch + 1`) and flags solo travelers.
* **Age Segmentation (`Age`):** Keeps missing ages as a separate category while grouping known ages by survival trends.

---

## Model Setup & 5-Fold Stratified CV Results

To prevent overfitting on a small tabular dataset, models were constrained with `max_depth=3`, `learning_rate=0.04`, `subsample=0.8`, `colsample_bytree=0.8`, and `L1/L2` regularization (`reg_alpha`, `reg_lambda`).

All preprocessing steps run strictly inside the `Pipeline` during **5-Fold Stratified Cross-Validation**:

| Model | 5-Fold CV Accuracy | Weighted F1 | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **XGBClassifier** | **83.39% (±0.78%)** | **83.16%** | **0.8808** |
| RandomForestClassifier | 82.94% (±0.94%) | 82.68% | 0.8737 |
| VotingClassifier (Soft) | 82.60% (±1.03%) | 82.33% | 0.8773 |
| LGBMClassifier | 82.38% (±0.94%) | 82.14% | 0.8833 |

---

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run training and cross-validation:
   ```bash
   python model.py
   ```

---

*Note: When submitted to the Kaggle Titanic competition as a benchmark test, this pipeline scored **0.78229** on the Public Leaderboard, ranking **3,272nd out of 11,282** participants (**Top 29%**) — [Kaggle Profile](https://www.kaggle.com/ahmetbalkz).*