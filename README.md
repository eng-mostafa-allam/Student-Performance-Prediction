# Student Performance Prediction (ML Pipeline)

An end-to-end supervised Machine Learning regression project developed for the **GDG on Campus — Benha University Shoubra Branch (GDGoC BUSB)** AI & ML track. The project predicts student exam scores based on 20 academic, behavioral, and socioeconomic factors using Python and Scikit-learn.

## Overview & Pipeline

1. **Data Cleaning & Preprocessing**
   - Loaded `StudentPerformanceFactors.csv` (6,607 initial rows, 20 features).
   - Handled missing values (`dropna`) and verified zero duplicate entries.
   - Identified and removed invalid score outliers (`Exam_Score > 100`), resulting in **6,377** clean records.

2. **Exploratory Data Analysis (EDA)**
   - Visualized exam score distributions, study hours vs. exam score relationships, and outlier boxplots using Matplotlib.

3. **Feature Encoding**
   - **Ordinal Encoding** (`OrdinalEncoder`) for ranked categorical features (e.g., Parental Involvement, Access to Resources, Motivation Level, Family Income, Teacher Quality).
   - **Label Encoding** (`LabelEncoder`) for binary features (`Extracurricular_Activities`, `Internet_Access`, `School_Type`, `Learning_Disabilities`, `Gender`).
   - **One-Hot Encoding** (`pd.get_dummies`) for nominal `Peer_Influence`.

4. **Model Training & Evaluation**
   - Performed a 75/25 train–test split (`4,782` training samples, `1,595` test samples).
   - Applied `StandardScaler` fitted strictly on the training set to prevent data leakage.
   - Trained a Scikit-learn `LinearRegression` model and visualized Actual vs. Predicted exam scores.

## Results

| Metric | Value |
| :--- | :--- |
| **R² Score** | `0.8001` |
| **MAE** | `0.427` |
| **RMSE** | `1.651` |

## Repository Contents

- `Project_GDG2.ipynb` — Complete Jupyter Notebook with EDA, preprocessing, modeling, and visualizations.
- `StudentPerformanceFactors.csv` — Raw dataset.
- `cleaned_student_performance.csv` — Exported cleaned and encoded dataset.

## Tech Stack

- **Python**, **Pandas**, **NumPy**, **Matplotlib**, **Scikit-learn**, **Jupyter Notebook**
