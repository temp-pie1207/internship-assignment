# Internship Assignment

Machine Learning & Data Preprocessing assignments and projects completed using Python (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`).

## Folder Structure

```text
internship-assignment/
├── README.md
├── .gitignore
└── week 1/
    ├── Financials.csv
    ├── assignment_1.py
    ├── assignment_2.py
    ├── assignment_3.py
    ├── mini project 1/
    │   ├── Titanic-Dataset.csv
    │   ├── mini_project_1.py
    │   ├── titanic_cleaned.csv
    │   ├── age_distribution.png
    │   └── screenshots/
    │       └── mini_project_1_output.png
    └── screenshots/
        ├── assignment_1_output.png
        ├── assignment_2_output.png
        └── assignment_3_output.png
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

## How to Run

```bash
cd "week 1"
python3 assignment_1.py
python3 assignment_2.py
python3 assignment_3.py

cd "mini project 1"
python3 mini_project_1.py
```
