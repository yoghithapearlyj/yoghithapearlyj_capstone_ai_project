# Part 2 – Supervised Machine Learning Model
## Dataset
Input Dataset:
cleaned_data.csv
This dataset was generated in Part 1 after preprocessing and exploratory data analysis.
## Objective
Build two predictive models:
1. Regression Model
2. Binary Classification Model
## Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- imbalanced-learn
## How to Run
Install dependencies
```bash
pip install -r requirements.txt
```
Run
```bash
python part2.py
```
or
Open
```
part2.ipynb
```
and Run All Cells.
# Regression Model
Target Variable
Example:
```
PageValues
```
Models Used
- Linear Regression
- Ridge Regression
Evaluation Metrics
- Mean Squared Error (MSE)
- R² Score
### Linear Regression
Linear Regression predicts a continuous numerical value by fitting the best straight line through the data.
### Ridge Regression
Ridge Regression is Linear Regression with L2 Regularization.
It helps reduce overfitting by shrinking large coefficients.
# Classification Model
Target Variable
Revenue
Models Used
- Logistic Regression
Class imbalance was handled using SMOTE.
## Train-Test Split
80% Training
20% Testing
Random State = 42
## Feature Scaling
StandardScaler was fitted only on the training data.
This prevents data leakage because the test data does not influence the scaling parameters.
## Evaluation Metrics
Classification
- Accuracy
- Precision
- Recall
- F1 Score
- ROC Curve
- AUC Score
Regression
- MSE
- R² Score
## Precision Formula
Precision = TP / (TP + FP)
Precision measures how many predicted positive samples were actually positive.
## Recall Formula
Recall = TP / (TP + FN)
Recall measures how many actual positive samples were correctly identified.
## Which Metric Matters More?
For online shopping prediction, Recall is generally more important because missing a customer who is likely to purchase (False Negative) means losing potential revenue.
However, Precision is also important because showing unnecessary promotions to non-buyers may increase costs.
## ROC Curve
The ROC curve illustrates the trade-off between True Positive Rate and False Positive Rate.
## AUC
Area Under Curve (AUC)
A higher AUC indicates better separation between purchasing and non-purchasing sessions.
# Decision Threshold Experiment
Thresholds Tested
- 0.30
- 0.40
- 0.50
- 0.60
- 0.70
Precision, Recall, and F1 Score were computed for each threshold.
The threshold with the highest F1-score was selected.
## Logistic Regression Regularization
Two Logistic Regression models were compared.
Model 1
C = 1.0
Model 2
C = 0.01
The parameter C controls the amount of regularization.
A smaller C applies stronger regularization, reducing model complexity.
## Bootstrap Confidence Interval
500 bootstrap samples were generated.
For each sample, the AUC difference between
C = 1.0
and
C = 0.01
was computed.
The mean AUC difference and 95% confidence interval were reported.
If the confidence interval excludes zero, the improvement is considered statistically reliable.
## Output Files
The project produces
```
plots/
    confusion_matrix.png
    roc_curve.png
    regression_comparison.png
models/
    logistic_regression.pkl
    linear_regression.pkl
    ridge_regression.pkl
    scaler.pkl
```