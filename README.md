# Airbnb Perfect Rating Prediction Model

Predicting whether an Airbnb listing will receive a perfect rating score using machine learning — combining structured listing data, host metrics, pricing features, and NLP-based text analysis.

---

## 🎯 Business Problem

Not all Airbnb listings are equal, and hosts often struggle to understand what drives guest satisfaction. This project builds a binary classifier to predict perfect ratings, helping identify the features that matter most — from how a listing is described to how experienced the host is.

---

## 📊 Dataset

- **Source:** Airbnb listing data (training + test split)
- **Target Variable:** `perfect_rating_score` (YES/NO)
- **Scale:** Thousands of listings across multiple cities

---

## 🔧 Feature Engineering

130+ features engineered across four categories:

- **Host Metrics:** Response rate, listing count, days since joining, time since first review
- **Property Details:** Accommodates, bedrooms, bathrooms, price per guest, amenities score
- **Text Analysis:** TF-IDF vectorization (30 features) from listing names and descriptions
- **Sentiment Analysis:** VADER sentiment scores (compound, positive, negative, neutral) on descriptions, summaries, and neighborhood overviews

---

## 🤖 Model Comparison

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 72.3% | — |
| Decision Tree | 66.5% | — |
| K-Nearest Neighbors | 67.2% | — |
| **LightGBM (Final)** | **76.4%** | **0.80** |

LightGBM selected as the final model for its superior accuracy, low false positive rate (9.6%), and strong AUC.

---

## 💡 Key Findings

- **Host experience is the strongest predictor** — days since host joined and time since first review are the top two features by importance
- **Value matters** — price per accommodation ratio is a significant driver of perfect ratings
- **Content quality signals trust** — amenities score and summary sentiment are among the top predictors
- Experienced hosts with well-priced, clearly described listings are significantly more likely to achieve perfect ratings

---

## 🛠️ Tech Stack

`Python` `LightGBM` `XGBoost` `scikit-learn` `NLTK` `VADER` `TF-IDF` `pandas` `matplotlib` `seaborn`

---

## 📁 Files

- `BUDT758T_Final_Project.ipynb` — Full analysis and modeling pipeline
- `airbnb_predictions.csv` — Final model predictions on test set
