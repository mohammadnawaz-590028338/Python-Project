#!/usr/bin/env python3
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import load


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict disease from patient features.")
    parser.add_argument("--model-path", default=None, help="Path to model .pkl artifact.")
    parser.add_argument("--age", type=float, required=True, help="Patient age.")
    parser.add_argument("--gender", required=True, help="Patient gender/sex.")
    parser.add_argument("--blood-pressure", type=float, required=True, help="Blood pressure value.")
    parser.add_argument("--glucose-level", type=float, required=True, help="Glucose level value.")
    parser.add_argument("--bmi", type=float, required=True, help="Body Mass Index value.")
    parser.add_argument("--symptoms", required=True, help="Symptoms text (comma/pipe/space separated).")
    return parser.parse_args()


def resolve_model_path(model_path_arg: str | None) -> Path:
    if model_path_arg:
        path = Path(model_path_arg).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Model artifact not found: {path}")
        return path

    candidates = [
        Path.cwd() / "best_disease_model.pkl",
        Path(__file__).resolve().parent / "best_disease_model.pkl",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    found = sorted(Path.cwd().glob("*.pkl"))
    if len(found) == 1:
        return found[0].resolve()

    raise FileNotFoundError(
        "No model artifact found. Provide --model-path or place best_disease_model.pkl in this directory."
    )


def _map_feature_values(feature_columns: list[str], args: argparse.Namespace) -> dict[str, Any]:
    canonical_values = {
        "age": args.age,
        "gender": args.gender,
        "bloodpressure": args.blood_pressure,
        "bp": args.blood_pressure,
        "glucoselevel": args.glucose_level,
        "glucose": args.glucose_level,
        "bloodglucose": args.glucose_level,
        "bmi": args.bmi,
        "bodymassindex": args.bmi,
        "symptoms": args.symptoms,
        "symptom": args.symptoms,
        "symptomstext": args.symptoms,
        "sex": args.gender,
    }
    ordered_fallback = [
        args.age,
        args.gender,
        args.blood_pressure,
        args.glucose_level,
        args.bmi,
        args.symptoms,
    ]

    row: dict[str, Any] = {}
    for idx, col in enumerate(feature_columns):
        key = _normalize_name(col)
        if key in canonical_values:
            row[col] = canonical_values[key]
        elif idx < len(ordered_fallback):
            row[col] = ordered_fallback[idx]
        else:
            row[col] = None
    return row


def _extract_model_and_features(artifact: Any) -> tuple[Any, list[str], dict[str, Any]]:
    if isinstance(artifact, dict):
        model = artifact.get("pipeline") or artifact.get("model")
        if model is None:
            raise ValueError("Invalid artifact: expected 'pipeline' or 'model'.")
        feature_columns = artifact.get("feature_columns")
        if not feature_columns:
            feature_columns = ["Age", "Gender", "BloodPressure", "GlucoseLevel", "BMI", "Symptoms"]
        metadata = {
            "focused_disease": artifact.get("focused_disease"),
            "target_labels": artifact.get("target_labels") or {},
        }
        return model, list(feature_columns), metadata
    return artifact, ["Age", "Gender", "BloodPressure", "GlucoseLevel", "BMI", "Symptoms"], {}


def main() -> None:
    args = parse_args()
    model_path = resolve_model_path(args.model_path)
    try:
        from train_model import _symptom_text as train_symptom_text

        setattr(sys.modules["__main__"], "_symptom_text", train_symptom_text)
    except Exception:
        pass
    artifact = load(model_path)
    model, feature_columns, metadata = _extract_model_and_features(artifact)

    row = _map_feature_values(feature_columns, args)
    input_df = pd.DataFrame([row], columns=feature_columns)

    predicted = model.predict(input_df)[0]
    focused_disease = metadata.get("focused_disease")
    target_labels = metadata.get("target_labels") or {}
    positive_label = target_labels.get("positive")
    negative_label = target_labels.get("negative")

    if focused_disease:
        print(f"Focused disease: {focused_disease}")

    if positive_label and str(predicted) == str(positive_label):
        print(f"Result: POSITIVE for {focused_disease or positive_label}")
    elif negative_label and str(predicted) == str(negative_label):
        print(f"Result: NEGATIVE for {focused_disease or positive_label or 'focused disease'}")
    else:
        print(f"Predicted class: {predicted}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        classes = list(getattr(model, "classes_", []))
        if classes and len(classes) == len(probabilities):
            probs_by_class = {str(cls): float(prob) for cls, prob in zip(classes, probabilities)}
            if positive_label and str(positive_label) in probs_by_class:
                positive_prob = probs_by_class[str(positive_label)]
                print(
                    f"Focused disease probability ({focused_disease or positive_label}, positive class): "
                    f"{positive_prob:.6f}"
                )
            pred_conf = probs_by_class.get(str(predicted))
            if pred_conf is not None:
                print(f"Predicted class confidence: {pred_conf:.6f}")
            print("Class probabilities:")
            print(json.dumps(probs_by_class, indent=2))
        else:
            print("Probabilities:")
            print(json.dumps([float(p) for p in probabilities], indent=2))


if __name__ == "__main__":
    main()
