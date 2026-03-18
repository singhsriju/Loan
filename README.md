# 🏦 Universal Bank — Loan Campaign Intelligence Dashboard

A professional Streamlit analytics dashboard for Universal Bank's marketing team to identify high-probability personal loan customers using machine learning.

---

## 🚀 Quick Start — Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/universal-bank-loan-dashboard.git
cd universal-bank-loan-dashboard

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

---

## 🌐 Deploy to Streamlit Cloud

1. Push this folder to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo
4. Set **Main file path** to `app.py`
5. Click **Deploy** — done!

---

## 📁 File Structure

```
universal_bank_app/
│
├── app.py                      # Main Streamlit application
├── UniversalBank.csv           # Training dataset
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 📊 Dashboard Sections

| Section | What It Shows |
|---------|---------------|
| 🏠 Overview | Dataset summary, quality flags, navigation guide |
| 📈 Descriptive Analytics | Customer demographics, product ownership, income distribution |
| 🔍 Diagnostic Analytics | Why customers accept/decline — correlation, segment analysis |
| 🤖 Predictive Models | Decision Tree, Random Forest, Gradient Boosted Tree — accuracy, precision, recall, F1, AUC-ROC, confusion matrices, ROC curve, feature importance |
| 🎯 Prescriptive Analytics | Campaign ROI simulator, high-value segments, targeting playbook |
| 📂 Predict New Data | Upload CSV → get predictions + download results |

---

## 🤖 Models Used

- **Decision Tree** — Interpretable baseline (max_depth=6)
- **Random Forest** — Ensemble method (150 trees)
- **Gradient Boosted Tree** — Best performing model (150 estimators, lr=0.08)

All models evaluated on 30% held-out test set with stratified split.

---

## 📋 Required Input Columns (for prediction upload)

`ID`, `Age`, `Experience`, `Income`, `ZIP Code`, `Family`, `CCAvg`, `Education`, `Mortgage`, `Securities Account`, `CD Account`, `Online`, `CreditCard`

---

## 🧹 Data Preprocessing

- `Experience`: Negative values clamped to 0 (52 rows affected)
- `ZIP Code`: Dropped — zero predictive power
- `Experience`: Dropped — 99.4% correlation with Age (multicollinearity)
- `ID`: Dropped — row identifier only

---

*Universal Bank · Marketing Analytics Suite · Built with Streamlit + scikit-learn*
