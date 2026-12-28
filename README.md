# Internship Assignment

Machine Learning & Data Preprocessing assignments completed using Python (`pandas`, `numpy`, `scikit-learn`) on the `Financials.csv` dataset.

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

## How to Run

```bash
cd "week 1"
python3 assignment_1.py
python3 assignment_2.py
python3 assignment_3.py
```
