# Customer Churn Prediction

Machine learning project that predicts whether a telecom customer is likely to churn (cancel their subscription), built as part of the SpacECE India Foundation AI/ML internship assessment.

## Project Description

Customer churn is one of the biggest costs for subscription-based businesses. This project uses the Telco Customer Churn dataset to build and compare two classification models that predict churn risk, so a business could proactively target at-risk customers with retention offers.

## Dataset

- **Source:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers, 21 columns (demographics, account info, services subscribed, churn label)

## Approach

1. **Data Cleaning** — Converted `TotalCharges` from text to numeric, identified and removed 11 rows with missing values (customers with 0 months tenure).
2. **Feature Selection** — Trained a Random Forest on all features, examined feature importance scores, and selected the 8 strongest predictors: `tenure`, `MonthlyCharges`, `Contract`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `PaperlessBilling`.
3. **Feature Analysis** — Visualized churn by contract type and by tenure to confirm which factors correlate with churn.
4. **Preprocessing** — Built a `ColumnTransformer` + `Pipeline` to scale numeric features and one-hot encode categorical features, bundled with the model.
5. **Modeling** — Trained and compared two classifiers: Logistic Regression and Random Forest.
6. **Evaluation** — Compared both models using Accuracy, Precision, Recall, F1-score, and Confusion Matrices.
7. **Deployment (Bonus)** — Built a Streamlit app where a user can input customer details and get a live churn prediction.

## Results

| Model               | Accuracy | Precision | Recall | F1-score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | 0.79     | 0.63      | 0.53   | 0.58     |
| Random Forest        | 0.78     | 0.61      | 0.53   | 0.57     |

Logistic Regression performed marginally better across all metrics with this feature set, likely because the strongest predictors (contract length, tenure) have a fairly linear relationship with churn, which favors a simpler linear model.

## Key Insights

- **Contract type is the strongest churn driver** — month-to-month customers churn far more than customers on 1-year or 2-year contracts.
- **Low-tenure customers are highest risk** — churn is concentrated in the first ~10 months; long-tenured customers rarely leave.
- **Recall (~53%) is the real limitation** — the model misses roughly half of actual churners, meaning a real deployment would benefit from more features or further tuning before being trusted for business decisions.

## Recommendations

- Target retention offers at new customers (<12 months tenure) on month-to-month contracts.
- Encourage customers without Online Security / Tech Support add-ons to subscribe — these correlate with lower churn.
- Consider incentivizing a switch from manual payment methods (e.g. electronic check) to automatic payment methods, which correlate with lower churn.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook, Streamlit

## Project Structure

```
├── churn_analysis_simple.ipynb   # Main notebook: cleaning, EDA, modeling, evaluation
├── app.py                        # Streamlit app for live churn prediction
├── churn_pipeline.pkl            # Saved trained model + preprocessing pipeline
├── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Dataset
└── README.md
```

## Setup & Usage

1. Clone the repo and install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter streamlit joblib
   ```
2. Open and run `churn_analysis_simple.ipynb` top to bottom. This trains both models and saves `churn_pipeline.pkl`.
3. Launch the prediction app:
   ```bash
   streamlit run app.py
   ```
4. Enter customer details in the form and click **Predict Churn Risk**.

## Author

Shivraj Yadav — AI/ML Internship Assessment Submission
