# Airbnb Perfect Rating Prediction Model

## Project Overview

This project implements a machine learning model to predict whether an Airbnb listing will receive a perfect rating score (YES/NO) based on various listing features and characteristics. The model uses advanced feature engineering techniques including text analysis, sentiment analysis, and engineered features to achieve high prediction accuracy.

## Problem Statement

The goal is to predict whether an Airbnb listing will achieve a "perfect rating score" based on various listing attributes such as:
- Host information and response rates
- Property characteristics (price, amenities, location)
- Text content analysis (descriptions, reviews)
- Temporal features (host experience, listing age)
- Sentiment analysis of listing descriptions

## Dataset

The project uses Airbnb listing data with the following structure:
- **Training Data**: `airbnb_train_x.csv` (features) + `airbnb_train_y.csv` (target)
- **Test Data**: `airbnb_test_x.csv` (features for prediction)
- **Target Variable**: `perfect_rating_score` (YES/NO)

### Key Features

#### Numerical Features
- Host metrics: `host_response_rate`, `host_listings_count`, `host_total_listings_count`
- Property details: `accommodates`, `bathrooms`, `bedrooms`, `beds`, `square_feet`
- Pricing: `price`, `weekly_price`, `monthly_price`, `security_deposit`, `cleaning_fee`
- Availability: `availability_30`, `availability_60`, `availability_90`, `availability_365`
- Guest information: `guests_included`, `extra_people`, `minimum_nights`, `maximum_nights`

#### Categorical Features
- Property types, room types, cancellation policies
- Host verification methods
- Location information (city, state, country)

#### Engineered Features
- **Temporal Features**: Days since host joined, time since first review
- **Text Analysis**: TF-IDF features from listing names and descriptions
- **Sentiment Analysis**: VADER sentiment scores for descriptions, summaries, and neighborhood overviews
- **Feature Scores**: Count of amenities, host verifications, space features
- **Ratio Features**: Price per accommodation, amenities per guest, etc.

## Methodology

### 1. Data Preprocessing
- **Missing Value Handling**: Strategic imputation using means, medians, and zero-filling
- **Feature Engineering**: Creation of 130+ engineered features
- **Text Processing**: TF-IDF vectorization with 30 features
- **Temporal Features**: Date-based calculations for host experience and listing age

### 2. Feature Engineering

#### Text Analysis
- **TF-IDF Vectorization**: 30 features from combined name and description text
- **Word Count Features**: Name and description word counts, average word lengths
- **Punctuation Analysis**: Exclamation and question mark counts
- **Keyword Flags**: Binary features for specific keywords in names and descriptions

#### Sentiment Analysis
- **VADER Sentiment**: Applied to name, description, summary, and neighborhood overview
- **Sentiment Features**: Compound, positive, negative, neutral scores
- **Interaction Features**: Sentiment compound × price

#### Engineered Ratios
- `amenities_per_guest`: Amenities count / (accommodates + 1)
- `feature_score_per_bedroom`: Feature count / (bedrooms + 1)
- `price_per_accommodates`: Price / accommodates
- `bathrooms_per_guest`, `bedrooms_per_guest`, `beds_per_bedroom`

### 3. Model Development

The project implements and compares multiple machine learning models:

#### Model Performance Comparison
1. **Linear Regression**: R² = 0.144, MSE = 0.175
2. **Logistic Regression**: Accuracy = 72.34%
3. **Decision Tree**: Accuracy = 66.51%, TPR = 43.53%, FPR = 24.23%
4. **K-Nearest Neighbors**: Accuracy = 67.23%
5. **LightGBM (Final Model)**: 
   - Accuracy: 76.38%
   - True Positive Rate: 41.45%
   - False Positive Rate: 9.61%
   - AUC: 0.801

### 4. Final Model: LightGBM

The LightGBM model was selected as the final model due to its superior performance:

#### Hyperparameters
```python
params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.01,
    'num_leaves': 63,
    'max_depth': -1,
    'min_child_samples': 20,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'n_estimators': 10000
}
```

#### Top Feature Importances
1. `days_since_host` (9129)
2. `time_since_first_review` (8032)
3. `price_per_accommodates` (3345)
4. `amenities_score` (3104)
5. `summary_score` (2924)

## Results and Insights

### Key Findings
1. **Host Experience Matters**: Days since host joined is the most important feature
2. **Review History**: Time since first review is highly predictive
3. **Value Proposition**: Price per accommodation ratio is significant
4. **Content Quality**: Amenities and summary scores are important predictors
5. **Balanced Performance**: Model achieves good accuracy while maintaining reasonable false positive rates

### Model Performance Metrics
- **Accuracy**: 76.38%
- **True Positive Rate**: 41.45%
- **False Positive Rate**: 9.61%
- **AUC Score**: 0.801

## Files Description

- `BUDT758T_Final_Project-1.ipynb`: Main Jupyter notebook containing the complete analysis
- `BUDT758T_Project_Report.pdf`: Detailed project report
- `airbnb_predictions.csv`: Final predictions on test set (generated by the model)

## Technologies Used

- **Python Libraries**: pandas, numpy, scikit-learn, lightgbm
- **Text Processing**: NLTK, TF-IDF vectorization
- **Sentiment Analysis**: VADER sentiment analyzer
- **Visualization**: matplotlib, seaborn
- **Model Training**: Google Colab environment

## Usage

1. **Data Preparation**: Ensure the required CSV files are in the correct directory
2. **Environment Setup**: Install required Python packages
3. **Run Analysis**: Execute the Jupyter notebook cells sequentially
4. **Generate Predictions**: The final model will output predictions to `airbnb_predictions.csv`

## Future Improvements

1. **Feature Selection**: Implement more sophisticated feature selection methods
2. **Hyperparameter Tuning**: Use Bayesian optimization for better parameter tuning
3. **Ensemble Methods**: Combine multiple models for improved performance
4. **Deep Learning**: Explore neural network approaches for text features
5. **Cross-Validation**: Implement k-fold cross-validation for more robust evaluation

## Author

This project was developed as part of the BUDT758T Data Mining course, focusing on practical application of machine learning techniques to real-world business problems.

## License

This project is for educational purposes. Please ensure compliance with Airbnb's terms of service when using their data. 