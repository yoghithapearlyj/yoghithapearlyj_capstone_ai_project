# Part 3 – Advanced Modeling: Ensembles, Hyperparameter Tuning & ML Pipeline
## Project Overview
This project builds advanced machine learning models for predicting online shopper purchase intention using the Online Shoppers Purchasing Intention dataset. The project compares multiple ensemble learning algorithms, performs hyperparameter tuning, builds a complete Scikit-learn pipeline, and serializes the best-performing model for deployment.
## Dataset
**Dataset:** Online Shoppers Purchasing Intention Dataset
Target Variable:
- Revenue (Binary Classification)
Features include:
- Administrative
- Informational
- ProductRelated
- BounceRates
- ExitRates
- PageValues
- Month
- VisitorType
- Weekend
- Browser
- Region
- TrafficType
- OperatingSystems
Categorical features were converted using One-Hot Encoding before model training.
## Libraries Used
- pandas
- numpy
- matplotlib
- scikit-learn
- joblib
# Tasks Completed
## 1. Decision Tree
Two Decision Tree models were trained.
### Baseline Decision Tree
- Default parameters
- Training Accuracy reported
- Test Accuracy reported
### Controlled Decision Tree
Parameters:
- max_depth = 5
- min_samples_split = 20
Training Accuracy and Test Accuracy were compared with the baseline model.
### Why the baseline tree overfits?
A fully grown Decision Tree memorizes the training data. It keeps splitting until almost every leaf becomes pure. As a result, it performs extremely well on training data but performs worse on unseen test data.
### max_depth
Limits how deep the tree can grow.
Advantages:
- Reduces overfitting
- Produces simpler models
- Improves generalization
### min_samples_split
Prevents splitting nodes containing very few samples.
Advantages:
- Reduces noisy splits
- Produces smoother decision boundaries
# 2. Gini vs Entropy
Two Decision Trees were compared.
### Gini Impurity
Formula
Gini = 1 − Σ(pi²)
where pi is the probability of class i.
Gini = 0 means every sample in the node belongs to a single class.
### Entropy
Formula
Entropy = − Σ(pi log₂(pi))
Entropy measures the amount of disorder or uncertainty.
# 3. Random Forest
Random Forest Parameters
- n_estimators = 100
- max_depth = 10
- random_state = 42
Metrics reported:
- Training Accuracy
- Test Accuracy
- ROC-AUC
Top 5 most important features were extracted using feature_importances_.
### Feature Importance
Random Forest computes feature importance using the average reduction in Gini Impurity contributed by each feature across all trees.
Unlike Linear Regression coefficients, feature importance only measures how useful a feature is for making decisions and not whether it has a positive or negative effect.
# 4. Bagging
Random Forest uses Bagging (Bootstrap Aggregation).
Each tree is trained using a bootstrap sample (random sampling with replacement).
At every split, only a random subset of features is considered.
Bagging reduces variance and improves model stability compared to a single Decision Tree.
# 5. Gradient Boosting
Gradient Boosting was trained using
- n_estimators = 100
- learning_rate = 0.1
Metrics reported
- Training Accuracy
- Test Accuracy
- ROC-AUC
# 6. Feature Ablation
The five least important features were removed.
A second Random Forest was trained.
The ROC-AUC of the full model and reduced model were compared.
Interpretation:
- Similar ROC-AUC indicates removed features contributed little information.
- Lower ROC-AUC indicates removed features were useful.
Removing unnecessary features reduces inference time and simplifies deployment.
# 7. Cross Validation
5-Fold Stratified Cross Validation was performed for
- Logistic Regression
- Controlled Decision Tree
- Random Forest
- Gradient Boosting
Metrics
- Mean ROC-AUC
- Standard Deviation
Cross-validation provides a more reliable estimate of model performance than a single train-test split because every sample is used for both training and validation.
# 8. Hyperparameter Tuning
GridSearchCV was performed using
Random Forest parameters
- n_estimators
- max_depth
- min_samples_leaf
Pipeline used
SimpleImputer
↓
StandardScaler
↓
RandomForestClassifier
The best parameters and best ROC-AUC score were reported.
Grid Search evaluates every possible parameter combination, whereas Randomized Search evaluates only a subset, making it faster for large search spaces.
# 9. Manual Learning Curve
The tuned model was trained using
- 20%
- 40%
- 60%
- 80%
- 100%
of the training dataset.
Training ROC-AUC and Test ROC-AUC were compared.
Interpretation
- Training AUC usually decreases as more training data is used.
- Test AUC generally increases with more data.
- This helps determine whether the model is limited by available data or model capacity.
# 10. Model Serialization
The best model was saved as
best_model.pkl
The model was successfully reloaded using
joblib.load()
Predictions were generated for two sample inputs.
# Final Recommendation
Among all evaluated models, the Random Forest with tuned hyperparameters achieved the best balance between predictive performance and generalization.
It provides strong ROC-AUC, handles nonlinear relationships well, reduces overfitting through ensemble learning, and is suitable for deployment in production environments.
# Project Structure
```
PART 3/
README.md
requirements.txt
part3.ipynb
models/
plots/
CSV files
```
# How to Run
1. Install the required libraries
```
pip install -r requirements.txt
```
2. Open the notebook.
3. Run all cells sequentially.
4. The notebook will automatically
- Train all models
- Save plots
- Save trained models
- Save CSV results
- Save best_model.pkl
# Output Files
Models
- random_forest.pkl
- random_forest_reduced.pkl
- gradient_boosting.pkl
- best_pipeline.pkl
- best_model.pkl
Plots
- top5_feature_importance.png
- gradient_boosting_roc.png
- feature_ablation.png
- cross_validation_comparison.png
- gridsearch_top10.png
- manual_learning_curve.png