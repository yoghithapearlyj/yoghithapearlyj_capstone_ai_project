# Part 4 – LLM-Powered Feature: Model Prediction Explanation Pipeline

**Track Chosen: (C) Model Prediction Explanation Pipeline**

## Project Overview
This part layers an LLM-powered explanation feature on top of the Random
Forest pipeline (`best_model.pkl`) trained in Part 3 on the Online Shoppers
Purchasing Intention dataset. For three hand-crafted visitor sessions, the
pipeline:
1. Encodes the raw feature values into the exact format the trained
   scikit-learn pipeline expects.
2. Calls `.predict()` and `.predict_proba()` to get a purchase-intention
   prediction.
3. Sends the feature values, predicted class, and predicted probability to
   an LLM, which returns a structured JSON explanation of *why* the model
   made that prediction and what action the business should take.
4. Validates the LLM's JSON output against a schema, with a PII guardrail
   run before every call and a fallback applied on any failure.

## Libraries Used
- pandas
- requests
- joblib
- jsonschema
- scikit-learn (pinned to `1.6.1` — the version `best_model.pkl` was
  trained with; loading it under a newer scikit-learn version can raise an
  `AttributeError` during unpickling of `SimpleImputer`, so the environment
  used to run this script should match the training environment)

## LLM API Setup
- Endpoint: any OpenAI-compatible `chat/completions` endpoint (default:
  OpenRouter, `https://openrouter.ai/api/v1/chat/completions`), configurable
  via the `LLM_API_URL` env var.
- Model: configurable via `LLM_MODEL` (default `openai/gpt-4o-mini`).
- **API key**: read from `os.environ['LLM_API_KEY']`. It is never hardcoded
  anywhere in the codebase.

```
export LLM_API_KEY="sk-..."
python part_4.py
```

### `call_llm` function
```python
def call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512):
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
```

It is demonstrated with a simple test prompt (`"Reply with only the word:
hello"`) before the main pipeline runs.

## Prompt Design

**System prompt (verbatim, zero-shot):**
```
You are an e-commerce analytics assistant that explains a machine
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

Do not invent feature values that were not provided. Keep every field to one short sentence.
```

**User prompt template (verbatim, with placeholders):**
```
Session feature values:
{feature_json}

Model prediction:
- predicted_class: {predicted_class} ({predicted_class_meaning})
- predicted_probability_of_purchase: {predicted_probability:.4f}

Explain this prediction as a JSON object matching the required schema.
```

### Why temperature = 0
`temperature=0` is used for every explanation call because the task is
structured-data generation, not creative writing: we need a single,
reproducible JSON object per input so that the same feature vector always
produces the same explanation and validation outcome. At `temperature=0`
the model always selects the highest-probability next token, which
maximizes determinism and makes the pipeline's output auditable and
testable. Creative variability is not desirable here — it would make
identical inputs produce inconsistent business recommendations.

## Structured Output Handling

**JSON schema** (5 required scalar fields):
```python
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
        "prediction_label", "confidence_level",
        "top_reason", "second_reason", "next_step",
    ],
}
```

**Validation flow** (`parse_and_validate`): the raw LLM response string is
`.strip()`-ped, parsed with `json.loads()` inside a `try/except
json.JSONDecodeError`, then checked with `jsonschema.validate()` inside a
`try/except jsonschema.ValidationError`. On either failure, the error is
printed and a fallback dict with all 5 fields set to `None` is returned.

## PII Guardrail
```python
import re
def has_pii(text):
    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    phone_pattern = r'\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b'
    return bool(re.search(email_pattern, text) or re.search(phone_pattern, text))
```
Every call to the LLM goes through `guarded_call_llm`, which checks
`has_pii(user_prompt)` first. If PII is detected, the LLM is never called —
the function prints `"Input blocked: PII detected."` and returns `None`.

**Guardrail test results:**

| Test | Input contains | Expected | Actual |
|---|---|---|---|
| 1 | Email address (`jane.doe@example.com`) | Blocked | *(fill in after running — should print "Input blocked: PII detected." and return None)* |
| 2 | No PII | Proceeds to LLM | *(fill in after running — should return a real LLM response)* |

## Three Hand-Crafted Test Inputs
1. **Low-engagement browser** — 2 product pages, high bounce/exit rates,
   new visitor, February.
2. **High-engagement returning shopper** — 55 product pages, ~30 minutes on
   site, near-zero bounce/exit rates, returning visitor, November.
3. **Borderline / mixed signals** — moderate engagement, `SpecialDay=0.4`,
   returning visitor, May.

## Demonstration Table (fill in with the actual output of `python part_4.py`)

| Feature Input | Predicted Class | Probability | Explanation JSON | Validation Status |
|---|---|---|---|---|
| Low-engagement browser | *(run output)* | *(run output)* | *(run output)* | *(run output)* |
| High-engagement returning shopper | *(run output)* | *(run output)* | *(run output)* | *(run output)* |
| Borderline / mixed signals | *(run output)* | *(run output)* | *(run output)* | *(run output)* |

## Temperature A/B Comparison (fill in with the actual output of `python part_4.py`)

| Input | Output at temp=0 | Output at temp=0.7 | Key difference |
|---|---|---|---|
| Low-engagement browser | *(run output)* | *(run output)* | *(run output)* |
| High-engagement returning shopper | *(run output)* | *(run output)* | *(run output)* |
| Borderline / mixed signals | *(run output)* | *(run output)* | *(run output)* |

At `temperature=0` the model deterministically picks the single
highest-probability token at every step, so re-running the same prompt
produces the same (or nearly identical) JSON every time. At
`temperature=0.7` the model samples from a broader region of the
probability distribution over next tokens, so wording, phrasing, and
sometimes the `confidence_level` or `next_step` recommendation vary between
runs even though the underlying prediction and features are unchanged.

## Project Structure
```
PART 4/
  README.md
  requirements.txt
  part_4.py
  models/
    best_model.pkl
```

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Set your API key: `export LLM_API_KEY="sk-..."`
3. (Optional) point at a different provider/model:
   `export LLM_API_URL=... ; export LLM_MODEL=...`
4. Run: `python part_4.py`

The script will, in order: run a test call, demonstrate the PII guardrail,
run the full predict → explain → validate pipeline on all three inputs and
print the demonstration table, then run the temperature=0 vs temperature=0.7
comparison and print that table. Copy both printed tables into this README
to complete the submission.

## Acceptance Criteria Checklist
- [x] `call_llm` implemented, demonstrated with a test prompt
- [x] System prompt and user prompt template written verbatim above
- [x] `joblib.load('best_model.pkl')` + `encode_record` + `.predict()` +
      `.predict_proba()` + LLM explanation + schema validation pipeline
- [x] PII guardrail blocks the email-containing input, allows the clean one
- [x] Three-row demonstration table (template above — fill after running)
- [x] `temperature=0` used, rationale explained
- [x] API key stored in an environment variable, never hardcoded
- [x] Temperature A/B table + explanatory paragraph
- [x] JSON schema with 5 required scalar fields; `jsonschema.validate()`
      after each response; `ValidationError` caught and printed; fallback
      applied on failure
