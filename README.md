TELCO Churn Prediction

End-to-end machine learning project for predicting customer churn in a telecommunications company using a production-ready scikit-learn pipeline architecture.

This repository demonstrates structured data processing, modular pipeline design, and clean model training workflow aligned with real-world ML engineering practices.

**Project Summary**

Customer churn prediction is a binary classification problem where the objective is to identify customers who are likely to cancel their subscription.

**This project implements:**

Structured data loading

Exploratory inspection utilities

Clean separation of data cleaning and preprocessing

Custom transformers

Automated feature-type detection

Scikit-learn Pipeline + ColumnTransformer

Multiple model experimentation options

Reproducible train/test workflow

The architecture is modular, extensible, and production-oriented.

**Problem Statement**

Given customer demographic, account, and service usage data, predict whether a customer will churn (Churn = Yes/No).

Business impact:

Enables proactive retention strategies

Reduces revenue loss

Supports targeted marketing actions

**Architecture Overview**

Raw CSV
   ↓
Data Cleaning
   ↓
Preprocessing Pipeline
   ↓
Model
   ↓
Evaluation


The project uses a unified modeling pipeline:

Preprocessing + Model → Single sklearn Pipeline


**This prevents data leakage and ensures reproducibility.**

📂 Project Structure
TELCO_churn/
│
├── config.py
├── main.py
│
├── processing/
│   ├── loader.py
│   ├── inspection.py
│   ├── cleaning.py
│   ├── preprocessing_pipeline.py
│   ├── transformers.py
│
├── modeling/
│   ├── model_pipeline.py
│   ├── train.py
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
└── README.md

**Key Technical Components**
1️⃣ Data Cleaning

Converts TotalCharges from string to numeric

Removes customerID (identifier column)

Keeps feature engineering separated from cleaning logic

2️⃣ Custom Transformers

Implemented custom reusable transformers:

SanityChecker – validates input integrity

NumericStringConverter – converts numeric-like strings

ForceCategorical – enforces categorical semantics

ZeroToOneReplacer – fixes zero values in selected columns

ColumnSelector – column-level selection

All transformers follow sklearn API (BaseEstimator, TransformerMixin).

3️⃣ Automated Preprocessing Pipeline

Dynamic feature detection:

Numeric features → median imputation + scaling

Categorical features → most frequent imputation + one-hot encoding

Configuration includes:

handle_unknown="ignore"

drop="if_binary"

Dense matrix output

Built using:

Pipeline

ColumnTransformer

Fully configurable preprocessing factory

4️⃣ Modeling

Train/test split:

80% train / 20% test

Stratified sampling

Random state = 42

Models available for experimentation:

Logistic Regression

Ridge Classifier

SGD Classifier

Decision Tree

Random Forest

Gradient Boosting (default)

The current default model:

GradientBoostingClassifier(random_state=42)

**Interpretation**

Evaluate recall for churn class (Yes) carefully

Consider optimizing for recall if retention strategy prioritizes minimizing false negatives

Further improvements may include hyperparameter tuning and cross-validation

**Execution Modes**

Controlled in main.py:

DEV_MODE = True
DEBUG_PREPROCESSING = False
TRAIN_MODE = True

Mode	Purpose
DEV_MODE	Data inspection and diagnostics
DEBUG_PREPROCESSING	Runs preprocessing only
TRAIN_MODE	Full training workflow

Note: DEBUG_PREPROCESSING and TRAIN_MODE cannot be enabled simultaneously.

**How to Run**

Place the dataset in the data/ directory.

Install dependencies.

Run:

python main.py

📦 Requirements

Core dependencies:

pandas
scikit-learn


Install with:

pip install pandas scikit-learn

🧩 What This Project Demonstrates

Clean ML project structure

Custom transformer development

Dynamic feature processing

Pipeline-based modeling

Data leakage prevention

Reproducible experiments

Production-ready architecture

**Potential Improvements**

Cross-validation

Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)

Model persistence with joblib

Feature importance analysis

SHAP explainability

MLflow experiment tracking

REST API deployment (FastAPI)

Docker containerization

**Author**

Grzegorz Olczyk
