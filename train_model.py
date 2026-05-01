#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def _find_column(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    normalized = {_normalize_name(c): c for c in df.columns}
    for candidate in candidates:
        key = _normalize_name(candidate)
        if key in normalized:
            return normalized[key]
    raise ValueError(
        f"Could not find required '{label}' column. "
        f"Expected one of: {', '.join(candidates)}. Available columns: {list(df.columns)}"
    )


def _symptom_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"[;/|]+", ",", regex=True)
        .str.replace(r"\s*,\s*", ",", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str], symptom_col: str, scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    symptom_transformer = Pipeline(
        steps=[
            ("to_text", FunctionTransformer(_symptom_text, validate=False)),
            (
                "tfidf",
                TfidfVectorizer(token_pattern=r"[^,\s]+", ngram_range=(1, 2), min_df=1),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
            ("symptoms", symptom_transformer, symptom_col),
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a disease prediction model.")
    parser.add_argument("dataset", help="Path to CSV dataset.")
    parser.add_argument("--output", default="best_disease_model.pkl", help="Output .pkl model path.")
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split ratio (default: 0.2).",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--target-col",
        default=None,
        help="Target column name. If omitted, auto-detects disease column.",
    )
    parser.add_argument(
        "--focus-disease",
        default="Diabetes",
        help="Disease to treat as the positive class for binary classification (default: Diabetes).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError("Dataset is empty.")

    age_col = _find_column(df, ["Age"], "age")
    gender_col = _find_column(df, ["Gender", "Sex"], "gender")
    bp_col = _find_column(df, ["Blood Pressure", "BloodPressure", "BP"], "blood pressure")
    glucose_col = _find_column(df, ["Glucose Level", "Glucose", "Blood Glucose"], "glucose level")
    bmi_col = _find_column(df, ["BMI", "Body Mass Index"], "bmi")
    symptom_col = _find_column(df, ["Symptoms", "Symptom", "Symptoms Text"], "symptoms")

    if args.target_col:
        target_col = _find_column(df, [args.target_col], "target")
    else:
        target_col = _find_column(
            df,
            ["Disease Prediction", "Disease", "Diagnosis", "Target", "Label"],
            "disease prediction target",
        )

    feature_cols = [age_col, gender_col, bp_col, glucose_col, bmi_col, symptom_col]
    model_df = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()

    X = model_df[feature_cols]
    disease_values = model_df[target_col].astype(str).str.strip()
    if disease_values.nunique() < 2:
        raise ValueError("Target needs at least two classes for training.")
    focus_disease_requested = str(args.focus_disease).strip()
    focus_key = _normalize_name(focus_disease_requested)
    if not focus_key:
        raise ValueError("Focus disease cannot be empty.")

    disease_keys = disease_values.map(_normalize_name)
    focus_matches = disease_values[disease_keys == focus_key]
    if focus_matches.empty:
        available_diseases = sorted(disease_values.dropna().unique())
        raise ValueError(
            f"Focus disease '{focus_disease_requested}' not found in target column '{target_col}'. "
            f"Available diseases: {available_diseases}"
        )

    focused_disease = focus_matches.iloc[0]
    positive_label = focused_disease
    negative_label = f"Not {focused_disease}"
    y = disease_keys.map(lambda key: positive_label if key == focus_key else negative_label)
    class_labels = [negative_label, positive_label]

    if y.nunique() < 2:
        raise ValueError(
            f"Binary target for focus disease '{focused_disease}' has only one class; "
            "ensure dataset has both positive and negative samples."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y if y.nunique() > 1 else None,
    )

    numeric_cols = [age_col, bp_col, glucose_col, bmi_col]
    categorical_cols = [gender_col]

    candidates = {
        "DecisionTree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, symptom_col, scale_numeric=False)),
                ("model", DecisionTreeClassifier(random_state=args.random_state)),
            ]
        ),
        "LogisticRegression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, symptom_col, scale_numeric=True)),
                (
                    "model",
                    LogisticRegression(max_iter=2000, solver="lbfgs"),
                ),
            ]
        ),
    }

    results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        report = classification_report(
            y_test,
            preds,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        )
        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "weighted_f1": f1_score(y_test, preds, average="weighted"),
            "positive_precision": report[positive_label]["precision"],
            "positive_recall": report[positive_label]["recall"],
            "positive_f1": report[positive_label]["f1-score"],
        }
        fitted_models[name] = pipeline

    best_name = max(results, key=lambda k: (results[k]["accuracy"], results[k]["weighted_f1"]))
    best_model = fitted_models[best_name]
    best_preds = best_model.predict(X_test)

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model_name": best_name,
        "pipeline": best_model,
        "feature_columns": feature_cols,
        "target_column": target_col,
        "focused_disease": focused_disease,
        "target_labels": {
            "positive": positive_label,
            "negative": negative_label,
        },
        "metrics": results[best_name],
    }
    dump(artifact, output_path)

    print("=== Disease Prediction Training Summary ===")
    print(f"Dataset: {dataset_path}")
    print(f"Rows used: {len(model_df)}")
    print(f"Binary target: positive='{positive_label}', negative='{negative_label}'")
    print("\nModel performance on test set:")
    for name, metrics in results.items():
        print(
            f"- {name}: accuracy={metrics['accuracy']:.4f}, weighted_f1={metrics['weighted_f1']:.4f}, "
            f"positive_precision={metrics['positive_precision']:.4f}, "
            f"positive_recall={metrics['positive_recall']:.4f}, "
            f"positive_f1={metrics['positive_f1']:.4f}"
        )
    print(f"\nSelected model: {best_name}")
    print(f"Saved artifact: {output_path}")
    print("\nClassification report (selected model):")
    print(classification_report(y_test, best_preds, labels=class_labels, zero_division=0))


if __name__ == "__main__":
    main()
