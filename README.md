# Internship Assignment

Machine Learning & Data Preprocessing assignments and projects completed using Python (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`).

## Folder Structure

```text
internship-assignment/
├── README.md
├── .gitignore
├── week 1/
│   ├── Financials.csv
│   ├── assignment_1.py
│   ├── assignment_2.py
│   ├── assignment_3.py
│   ├── mini project 1/
│   │   ├── Titanic-Dataset.csv
│   │   ├── mini_project_1.py
│   │   ├── titanic_cleaned.csv
│   │   ├── age_distribution.png
│   │   └── screenshots/
│   │       └── mini_project_1_output.png
│   └── screenshots/
│       ├── assignment_1_output.png
│       ├── assignment_2_output.png
│       └── assignment_3_output.png
└── week 2/
    ├── practice questions/
    │   ├── titanic_data.py
    │   ├── question_1.py
    │   ├── question_2.py
    │   ├── question_3.py
    │   ├── question_4.py
    │   ├── confusion_matrix.png
    │   ├── model_comparison.png
    │   ├── max_depth_tuning.png
    │   └── screenshots/
    │       ├── question_1_output.png
    │       ├── question_2_output.png
    │       ├── question_3_output.png
    │       └── question_4_output.png
    ├── assignments/
    │   ├── assignment_1.py
    │   ├── assignment_2.py
    │   └── screenshots/
    │       ├── assignment_1_output.png
    │       └── assignment_2_output.png
    └── mini project 2/
        ├── Housing.csv
        ├── mini_project_2.py
        ├── housing_predictions.csv
        ├── predicted_vs_actual.png
        └── screenshots/
            └── mini_project_2_output.png
```

## Week 1 Assignments

### 1. Load Dataset & Summarize Basic Stats (`.info()`, `.describe()`)
- **Script:** [assignment_1.py](week%201/assignment_1.py)
- **Dataset:** [Financials.csv](week%201/Financials.csv) (`700` rows × `16` columns)
- **Summary:** Loads `Financials.csv`, inspects raw headers/types, cleans header whitespace and accounting-formatted currency strings (`$(...)` negatives, `$`, `,`, `$-`), and prints `.info()`, `.describe()`, `.describe(include='object')`, missing-value counts, and duplicate check.

![Assignment 1 Output](week%201/screenshots/assignment_1_output.png)

---

### 2. Handle Missing Data Using Mean/Median Imputation
- **Script:** [assignment_2.py](week%201/assignment_2.py)
- **Summary:** Identifies missing values generated from `'$-'` placeholders in `Discounts` (`53` missing, `7.57%`) and `Profit` (`5` missing, `0.71%`), applies both **mean** and **median** imputation via Pandas `.fillna()` (cross-checked against `sklearn.impute.SimpleImputer`), and compares summary statistics before and after imputation.

![Assignment 2 Output](week%201/screenshots/assignment_2_output.png)

---

### 3. Encode Categorical Variables Using `LabelEncoder` & `OneHotEncoder`
- **Script:** [assignment_3.py](week%201/assignment_3.py)
- **Summary:** Applies `LabelEncoder` to `Discount Band` and `Segment` (with mapping & `.inverse_transform()` check), and `OneHotEncoder(sparse_output=False)` to `['Segment', 'Country', 'Product', 'Discount Band']` (`20` binary indicator columns; also demonstrates `drop='first'` with `16` columns).

![Assignment 3 Output](week%201/screenshots/assignment_3_output.png)

---

## Mini Project 1: Titanic Survival Prediction – Data Cleaning Project

- **Script:** [mini_project_1.py](week%201/mini%20project%201/mini_project_1.py)
- **Raw Dataset:** [Titanic-Dataset.csv](week%201/mini%20project%201/Titanic-Dataset.csv) (`891` rows × `12` columns)
- **Cleaned Output CSV:** [titanic_cleaned.csv](week%201/mini%20project%201/titanic_cleaned.csv) (`891` rows × `12` numeric columns, `0` nulls)
- **Tasks Completed:**
  - Cleaned missing data (`Age` imputed via `(Pclass, Sex)` group medians, `Embarked` imputed with mode `'S'`, `Cabin` converted to `Has_Cabin` indicator).
  - Encoded `Sex` using `LabelEncoder` (`Sex_Encoded`) and `Embarked` using `OneHotEncoder` (`Embarked_C`, `Embarked_Q`, `Embarked_S`).
  - Visualized `Age` distribution before vs. after imputation and by survival status using Matplotlib & Seaborn.
  - Exported the cleaned dataset to `titanic_cleaned.csv`.

![Titanic Age Distribution](week%201/mini%20project%201/age_distribution.png)

![Mini Project 1 Output](week%201/mini%20project%201/screenshots/mini_project_1_output.png)

---

## Week 2 – Classification & Regression Models

### Practice Questions (`week 2/practice questions/`)
- **Shared Helper:** [titanic_data.py](week%202/practice%20questions/titanic_data.py) (uses `titanic_cleaned.csv`, stratified `712` train / `179` test split)
1. **Train Logistic Regression on Titanic Dataset:** [question_1.py](week%202/practice%20questions/question_1.py) — Train Accuracy `0.8118`, Test Accuracy `0.8101`.
2. **Confusion Matrix & Accuracy Score:** [question_2.py](week%202/practice%20questions/question_2.py) — Confusion matrix `[[96, 14], [20, 49]]` and classification report.
3. **Compare `DecisionTreeClassifier` vs. `KNeighborsClassifier`:** [question_3.py](week%202/practice%20questions/question_3.py) — Default Decision Tree Test `0.7709` (Train `0.9860`) vs. `KNN (k=5)` Test `0.7989` (`k=7` Test `0.8045`).
4. **Tune `max_depth` of Decision Tree:** [question_4.py](week%202/practice%20questions/question_4.py) — Underfits at `max_depth=1..2`, peaks at `max_depth=3` (`0.7933` test accuracy, smallest gap `0.0396`), overfits from `5` to `None`.

![Question 1 Output](week%202/practice%20questions/screenshots/question_1_output.png)
![Confusion Matrix](week%202/practice%20questions/confusion_matrix.png)
![Question 2 Output](week%202/practice%20questions/screenshots/question_2_output.png)
![Model Comparison](week%202/practice%20questions/model_comparison.png)
![Question 3 Output](week%202/practice%20questions/screenshots/question_3_output.png)
![Max Depth Tuning](week%202/practice%20questions/max_depth_tuning.png)
![Question 4 Output](week%202/practice%20questions/screenshots/question_4_output.png)

### Week 2 Assignments (`week 2/assignments/`)
1. **Linear Regression on Housing Dataset:** [assignment_1.py](week%202/assignments/assignment_1.py) — One-hot encodes categorical columns & scales numeric features on `Housing.csv` (`545` × `13`), achieving Train $R^2$ = `0.6859`, Test $R^2$ = `0.6529`.
2. **Logistic Regression on Titanic Dataset:** [assignment_2.py](week%202/assignments/assignment_2.py) — Test Accuracy = `0.8101`, Test ROC-AUC = `0.8383`.

![Week 2 Assignment 1 Output](week%202/assignments/screenshots/assignment_1_output.png)
![Week 2 Assignment 2 Output](week%202/assignments/screenshots/assignment_2_output.png)

### Mini Project 2: House Price Prediction Model (`week 2/mini project 2/`)
- **Script:** [mini_project_2.py](week%202/mini%20project%202/mini_project_2.py)
- **Dataset:** [Housing.csv](week%202/mini%20project%202/Housing.csv) (`545` rows × `13` columns)
- **Predictions CSV:** [housing_predictions.csv](week%202/mini%20project%202/housing_predictions.csv) (`109` test predictions)
- **Summary:** Trains a Linear Regression pipeline (Test $R^2$ = `0.6529` vs. numeric-only baseline `0.5464`), predicts house prices, and plots Predicted vs. Actual prices and prediction residuals.

![Predicted vs Actual House Prices](week%202/mini%20project%202/predicted_vs_actual.png)
![Mini Project 2 Output](week%202/mini%20project%202/screenshots/mini_project_2_output.png)

## How to Run

```bash
# Week 1
cd "week 1"
python3 assignment_1.py
python3 assignment_2.py
python3 assignment_3.py

cd "mini project 1"
python3 mini_project_1.py

# Week 2
cd "../../week 2/practice questions"
python3 question_1.py
python3 question_2.py
python3 question_3.py
python3 question_4.py

cd "../assignments"
python3 assignment_1.py
python3 assignment_2.py

cd "../mini project 2"
python3 mini_project_2.py
```
