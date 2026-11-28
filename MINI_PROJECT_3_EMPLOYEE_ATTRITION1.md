# Mini Project 3: Employee Attrition Analysis and Prediction

##Train an evaluated preprocessing/model pipeline

```python
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/employee_attrition.csv")
MODEL_PATH = Path("attrition_model.joblib")
TARGET = "Attrition"
DROP_COLUMNS = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]


def main():
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(axis="columns", how="all")
    data = data.drop(columns=[column for column in DROP_COLUMNS if column in data], errors="ignore")
    if TARGET not in data:
        raise ValueError(f"Expected target column {TARGET!r}; inspect the CSV headers.")

    target_values = data[TARGET].astype(str).str.strip().str.lower()
    y = target_values.map({"yes": 1, "1": 1, "true": 1, "no": 0, "0": 0, "false": 0})
    if y.isna().any():
        raise ValueError("Attrition must contain Yes/No or 1/0 values.")
    X = data.drop(columns=[TARGET])

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical_features,
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    print(classification_report(y_test, predictions, target_names=["Stayed", "Left"], zero_division=0))
    print("Confusion matrix [Stayed, Left]:")
    print(confusion_matrix(y_test, predictions))
    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.3f}")
    joblib.dump({"model": model, "input_columns": X.columns.tolist()}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
```

```python
from sklearn.ensemble import RandomForestClassifier

performance_data = data.dropna(subset=["PerformanceRating"]).copy()
y_performance = pd.to_numeric(performance_data["PerformanceRating"], errors="coerce")
valid_rows = y_performance.notna()
y_performance = y_performance.loc[valid_rows].astype(int)
X_performance = performance_data.loc[valid_rows].drop(
    columns=[TARGET, "PerformanceRating"], errors="ignore"
)
numeric_performance = X_performance.select_dtypes(include="number").columns.tolist()
categorical_performance = X_performance.select_dtypes(exclude="number").columns.tolist()
performance_preprocessing = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            numeric_performance,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_performance,
        ),
    ]
)
performance_model = Pipeline(
    steps=[
        ("preprocessing", performance_preprocessing),
        ("classifier", RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")),
    ]
)
stratify_values = y_performance if y_performance.value_counts().min() >= 2 else None
X_train_perf, X_test_perf, y_train_perf, y_test_perf = train_test_split(
    X_performance, y_performance, test_size=0.25, random_state=42, stratify=stratify_values
)
performance_model.fit(X_train_perf, y_train_perf)
performance_prediction = performance_model.predict(X_test_perf)
print(classification_report(y_test_perf, performance_prediction, zero_division=0))
joblib.dump(
    {"model": performance_model, "input_columns": X_performance.columns.tolist()},
    "performance_model.joblib",
)
```

##Inspect drivers and data quality

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(
    model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42
)
for index in importance.importances_mean.argsort()[::-1][:10]:
    print(X_test.columns[index], importance.importances_mean[index])
```
##Create the Streamlit app

Create `app.py`:

```python
import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Employee Attrition Analysis", layout="wide")
st.title("Employee Attrition Analysis")
st.caption("Educational model output only; not a basis for decisions about individuals.")

data = pd.read_csv("data/employee_attrition.csv")
target = data["Attrition"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"])
st.metric("Employees in dataset", f"{len(data):,}")
st.metric("Observed attrition rate", f"{target.mean():.1%}")

department_column = "Department"
if department_column in data:
    st.subheader("Attrition rate by department")
    rate = data.assign(attrition=target).groupby(department_column)["attrition"].mean()
    st.bar_chart(rate)

bundle = joblib.load("attrition_model.joblib")
model = bundle["model"]
input_columns = bundle["input_columns"]
scoring_rows = data.drop(columns=["Attrition"], errors="ignore")
scoring_rows = scoring_rows.drop(
    columns=[column for column in ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]
             if column in scoring_rows],
    errors="ignore",
)
scoring_rows = scoring_rows.reindex(columns=input_columns)
scoring_rows = scoring_rows.fillna({column: "Unknown" for column in scoring_rows.select_dtypes(exclude="number")})
probability = model.predict_proba(scoring_rows)[:, 1]
result = pd.DataFrame({"Predicted attrition probability": probability})
st.subheader("Model scores (training-data demonstration)")
st.dataframe(result.sort_values("Predicted attrition probability", ascending=False).head(20))
st.info("Do not use individual scores to make employment decisions. Review aggregate patterns and model limitations.")
```