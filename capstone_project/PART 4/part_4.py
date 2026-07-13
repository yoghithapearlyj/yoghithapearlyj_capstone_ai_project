# -*- coding: utf-8 -*-
"""
PART 4 — LLM-Powered Feature
Track Chosen: (C) Model Prediction Explanation Pipeline

This script loads the best-performing model produced in Part 3
(models/best_model.pkl — a scikit-learn Pipeline: SimpleImputer ->
StandardScaler -> RandomForestClassifier), runs three hand-crafted
feature-vector inputs through it, and asks an LLM (via any OpenAI-
compatible chat-completions HTTP API, e.g. OpenRouter) to explain
each prediction as a validated JSON object.

Run:
    export LLM_API_KEY="sk-..."
    python part_4.py
"""

import os
import re
import json
import joblib
import pandas as pd
import requests
from jsonschema import validate, ValidationError

# ==========================================================
# PATHS
# ==========================================================

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
MODELS_PATH = os.path.join(BASE_PATH, "models")
BEST_MODEL_PATH = os.path.join(MODELS_PATH, "best_model.pkl")

# ==========================================================
# LLM API CONFIGURATION
# ==========================================================
# API key is read from an environment variable — never hardcoded.

LLM_API_KEY = os.environ.get("LLM_API_KEY")
LLM_API_URL = os.environ.get(
    "LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions"
)
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-4o-mini")


def call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512):
    """
    Calls a chat-completions style LLM API and returns the plain-text
    content of the model's reply, or None on failure.
    """
    if not LLM_API_KEY:
        print("LLM_API_KEY is not set. Skipping call_llm().")
        return None

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }

    response = requests.post(LLM_API_URL, headers=headers, json=payload)

    if response.status_code != 200:
        print("LLM API call failed. Status code:", response.status_code)
        print(response.text)
        return None

    return response.json()["choices"][0]["message"]["content"]


# ==========================================================
# TEST CALL — sanity check the connection
# ==========================================================

def demo_test_call():
    print("=" * 60)
    print("TEST CALL")
    print("=" * 60)
    result = call_llm(
        system_prompt="You are a terse assistant.",
        user_prompt="Reply with only the word: hello",
        temperature=0.0,
        max_tokens=10,
    )
    print("Response:", result)
    return result


# ==========================================================
# PII GUARDRAIL
# ==========================================================

def has_pii(text):
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    phone_pattern = r'\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b'
    return bool(re.search(email_pattern, text) or re.search(phone_pattern, text))


def guarded_call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512):
    """Wraps call_llm with the PII guardrail. Returns None (and prints a
    message) if the user_prompt contains an email address or phone number."""
    if has_pii(user_prompt):
        print("Input blocked: PII detected.")
        return None
    return call_llm(system_prompt, user_prompt, temperature, max_tokens)


def demo_pii_guardrail():
    print("=" * 60)
    print("PII GUARDRAIL DEMONSTRATION")
    print("=" * 60)

    blocked_input = (
        "Customer feature summary. Contact: jane.doe@example.com. "
        "ProductRelated=12, BounceRates=0.01, predicted_class=1."
    )
    clean_input = (
        "Customer feature summary. ProductRelated=12, BounceRates=0.01, "
        "predicted_class=1, predicted_probability=0.87."
    )

    print("\n[Test 1] Input WITH an email address (should be BLOCKED):")
    print(blocked_input)
    result_blocked = guarded_call_llm(
        system_prompt="You are a helpful assistant.",
        user_prompt=blocked_input,
    )
    print("Result:", result_blocked)

    print("\n[Test 2] Clean input with no PII (should PROCEED to the LLM):")
    print(clean_input)
    result_clean = guarded_call_llm(
        system_prompt="You are a helpful assistant. Reply in one short sentence.",
        user_prompt=clean_input,
    )
    print("Result:", result_clean)

    return result_blocked, result_clean


# ==========================================================
# MODEL LOADING + FEATURE ENCODING
# ==========================================================

# Exact column order the pipeline was fit on (from best_model.feature_names_in_)
FEATURE_COLUMNS = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "SpecialDay", "OperatingSystems", "Browser",
    "Region", "TrafficType", "Weekend", "Month_Dec", "Month_Feb", "Month_Jul",
    "Month_June", "Month_Mar", "Month_May", "Month_Nov", "Month_Oct",
    "Month_Sep", "VisitorType_Other", "VisitorType_Returning_Visitor",
]

# One-hot categories retained after pd.get_dummies(..., drop_first=True)
# in Part 3. Baselines dropped: Month == "Aug", VisitorType == "New_Visitor".
MONTH_DUMMY_CATEGORIES = ["Dec", "Feb", "Jul", "June", "Mar", "May", "Nov", "Oct", "Sep"]
VISITOR_DUMMY_CATEGORIES = ["Other", "Returning_Visitor"]

NUMERIC_FIELDS = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "SpecialDay", "OperatingSystems", "Browser",
    "Region", "TrafficType", "Weekend",
]


def encode_record(features: dict) -> pd.DataFrame:
    """
    Preprocesses a raw feature dict (as a human/analyst would supply it,
    with Month and VisitorType as plain category strings) into the
    one-hot-encoded, correctly-ordered single-row DataFrame the
    best_model.pkl pipeline expects. The pipeline itself performs
    imputation and scaling, so encode_record only needs to reproduce
    the one-hot encoding step from Part 3.
    """
    row = {field: features[field] for field in NUMERIC_FIELDS}

    month = features["Month"]
    for m in MONTH_DUMMY_CATEGORIES:
        row[f"Month_{m}"] = 1 if month == m else 0

    visitor_type = features["VisitorType"]
    for v in VISITOR_DUMMY_CATEGORIES:
        row[f"VisitorType_{v}"] = 1 if visitor_type == v else 0

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


# ==========================================================
# THREE HAND-CRAFTED TEST INPUTS
# ==========================================================

TEST_INPUTS = [
    {
        "label": "Low-engagement browser",
        "features": {
            "Administrative": 0, "Administrative_Duration": 0.0,
            "Informational": 0, "Informational_Duration": 0.0,
            "ProductRelated": 2, "ProductRelated_Duration": 25.0,
            "BounceRates": 0.20, "ExitRates": 0.20, "SpecialDay": 0.0,
            "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
            "Weekend": 0, "Month": "Feb", "VisitorType": "New_Visitor",
        },
    },
    {
        "label": "High-engagement returning shopper",
        "features": {
            "Administrative": 4, "Administrative_Duration": 120.0,
            "Informational": 3, "Informational_Duration": 90.0,
            "ProductRelated": 55, "ProductRelated_Duration": 1800.0,
            "BounceRates": 0.002, "ExitRates": 0.01, "SpecialDay": 0.0,
            "OperatingSystems": 2, "Browser": 4, "Region": 3, "TrafficType": 1,
            "Weekend": 1, "Month": "Nov", "VisitorType": "Returning_Visitor",
        },
    },
    {
        "label": "Borderline / mixed signals",
        "features": {
            "Administrative": 1, "Administrative_Duration": 15.0,
            "Informational": 1, "Informational_Duration": 20.0,
            "ProductRelated": 15, "ProductRelated_Duration": 350.0,
            "BounceRates": 0.03, "ExitRates": 0.05, "SpecialDay": 0.4,
            "OperatingSystems": 3, "Browser": 2, "Region": 4, "TrafficType": 3,
            "Weekend": 0, "Month": "May", "VisitorType": "Returning_Visitor",
        },
    },
]

# ==========================================================
# JSON SCHEMA FOR THE LLM EXPLANATION
# ==========================================================

EXPLANATION_SCHEMA = {
    "type": "object",
    "properties": {
        "prediction_label": {"type": "string"},
        "confidence_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "top_reason": {"type": "string"},
        "second_reason": {"type": "string"},
        "next_step": {"type": "string"},
    },
    "required": [
        "prediction_label",
        "confidence_level",
        "top_reason",
        "second_reason",
        "next_step",
    ],
}

FALLBACK_EXPLANATION = {
    "prediction_label": None,
    "confidence_level": None,
    "top_reason": None,
    "second_reason": None,
    "next_step": None,
}

# ==========================================================
# PROMPT DESIGN (zero-shot, temperature=0)
# ==========================================================

EXPLANATION_SYSTEM_PROMPT = """You are an e-commerce analytics assistant that explains a machine
learning model's purchase-intention predictions to a non-technical
business stakeholder. You will be given the raw session feature
values for one website visitor, the model's predicted class
(1 = will purchase / Revenue=True, 0 = will not purchase), and the
model's predicted probability for that class.

Respond with ONLY a single valid JSON object (no markdown fences, no
prose before or after it) containing exactly these fields:
- prediction_label: string, a short human-readable label for the prediction (e.g. "Likely to purchase" or "Unlikely to purchase")
- confidence_level: one of "low", "medium", "high", based on how far the predicted probability is from 0.5
- top_reason: string, the single most important feature/behavior driving this prediction
- second_reason: string, the second most important feature/behavior driving this prediction
- next_step: string, one concrete, actionable recommendation for the business (e.g. a retention or conversion action)

Do not invent feature values that were not provided. Keep every field to one short sentence."""

USER_PROMPT_TEMPLATE = """Session feature values:
{feature_json}

Model prediction:
- predicted_class: {predicted_class} ({predicted_class_meaning})
- predicted_probability_of_purchase: {predicted_probability:.4f}

Explain this prediction as a JSON object matching the required schema."""


def build_user_prompt(features, predicted_class, predicted_probability):
    meaning = "will purchase (Revenue=True)" if predicted_class == 1 else "will not purchase (Revenue=False)"
    return USER_PROMPT_TEMPLATE.format(
        feature_json=json.dumps(features, indent=2),
        predicted_class=predicted_class,
        predicted_class_meaning=meaning,
        predicted_probability=predicted_probability,
    )


# ==========================================================
# PARSE + VALIDATE
# ==========================================================

def parse_and_validate(raw_response):
    """Strips, parses as JSON, and validates against EXPLANATION_SCHEMA.
    Returns (parsed_dict_or_fallback, status_string)."""
    if raw_response is None:
        return dict(FALLBACK_EXPLANATION), "fail (no response)"

    try:
        parsed = json.loads(raw_response.strip())
    except json.JSONDecodeError as e:
        print("JSON decode error:", e)
        return dict(FALLBACK_EXPLANATION), f"fail (JSONDecodeError: {e})"

    try:
        validate(instance=parsed, schema=EXPLANATION_SCHEMA)
    except ValidationError as e:
        print("Schema validation error:", e.message)
        return dict(FALLBACK_EXPLANATION), f"fail (ValidationError: {e.message})"

    return parsed, "pass"


# ==========================================================
# MAIN PIPELINE: predict -> explain -> validate
# ==========================================================

def run_pipeline():
    print("=" * 60)
    print("LOADING BEST MODEL")
    print("=" * 60)
    model = joblib.load(BEST_MODEL_PATH)
    print("Loaded:", BEST_MODEL_PATH)

    demo_rows = []

    for item in TEST_INPUTS:
        label = item["label"]
        features = item["features"]

        encoded = encode_record(features)
        predicted_class = int(model.predict(encoded)[0])
        predicted_proba = float(model.predict_proba(encoded)[0][1])

        user_prompt = build_user_prompt(features, predicted_class, predicted_proba)

        print("\n" + "-" * 60)
        print("INPUT:", label)
        print("Feature values:", features)
        print("Predicted class:", predicted_class)
        print("Predicted probability (purchase):", round(predicted_proba, 4))

        raw_response = guarded_call_llm(
            system_prompt=EXPLANATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        print("Raw LLM response:", raw_response)

        explanation, status = parse_and_validate(raw_response)
        print("Validation outcome:", status)
        print("Explanation:", explanation)

        demo_rows.append({
            "Feature Input": label,
            "Predicted Class": predicted_class,
            "Probability": round(predicted_proba, 4),
            "Explanation JSON": explanation,
            "Validation Status": status,
        })

    demo_table = pd.DataFrame(demo_rows)
    print("\n" + "=" * 60)
    print("THREE-ROW DEMONSTRATION TABLE")
    print("=" * 60)
    print(demo_table.to_string(index=False))

    return demo_table


# ==========================================================
# TEMPERATURE A/B COMPARISON (temp=0 vs temp=0.7)
# ==========================================================

def run_temperature_comparison():
    print("\n" + "=" * 60)
    print("TEMPERATURE A/B COMPARISON (temp=0 vs temp=0.7)")
    print("=" * 60)

    model = joblib.load(BEST_MODEL_PATH)
    rows = []

    for item in TEST_INPUTS:
        label = item["label"]
        features = item["features"]
        encoded = encode_record(features)
        predicted_class = int(model.predict(encoded)[0])
        predicted_proba = float(model.predict_proba(encoded)[0][1])
        user_prompt = build_user_prompt(features, predicted_class, predicted_proba)

        output_temp0 = guarded_call_llm(
            system_prompt=EXPLANATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
        )
        output_temp07 = guarded_call_llm(
            system_prompt=EXPLANATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.7,
        )

        print(f"\nInput: {label}")
        print("temp=0.0 ->", output_temp0)
        print("temp=0.7 ->", output_temp07)

        rows.append({
            "Input": label,
            "Output (temp=0)": output_temp0,
            "Output (temp=0.7)": output_temp07,
        })

    comparison_table = pd.DataFrame(rows)
    print("\nTemperature comparison table:")
    print(comparison_table.to_string(index=False))
    return comparison_table


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":
    demo_test_call()
    demo_pii_guardrail()
    run_pipeline()
    run_temperature_comparison()
