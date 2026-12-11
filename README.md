# Loan Approval Prediction Using Machine Learning

## Project Overview
This project predicts whether a loan application is likely to be Approved or Rejected using machine learning. It uses applicant financial details, credit scores, and asset information to train a Support Vector Machine (SVM) classifier.

An interactive web interface was developed using Gradio, allowing users to enter applicant details and receive predictions.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Support Vector Machine (SVM)
- Gradio
- Google Colab

## Dataset
- 4,269 records
- 13 original columns
- 11 input features after excluding the loan ID and target
- Target variable: `loan_status` (Approved / Rejected)

## Project Workflow
1. Data loading and exploration
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Train-test split
5. Feature scaling and categorical encoding
6. SVM model training
7. Hyperparameter tuning using GridSearchCV
8. Model evaluation
9. Interactive prediction interface using Gradio

## Model Performance
- Algorithm: Support Vector Machine (RBF Kernel)
- Test Accuracy: 95.32%
- ROC-AUC Score: 0.9895
- Train-test split: 80:20
- Cross-validation: 5-fold

## Interactive Application
The Gradio interface accepts applicant details and predicts the likely loan status.

## Repository Files
- `Loan_Approval_Prediction.ipynb` – Complete project notebook.
- `loan_approval_svm.pkl` – Trained machine learning pipeline.

## Disclaimer
This project is developed for educational purposes. Predictions are based on the selected dataset and should not be treated as actual financial or loan approval decisions.
