"""Sentiment analysis with Amazon Bedrock.

Reads ``sentiment_dataset.csv`` (100 short reviews) and asks Claude on Bedrock
to classify each one as very_negative / negative / neutral / positive /
very_positive.  At the end it prints a simple accuracy score by comparing the
LLM predictions against the ground-truth labels in the CSV.

This is a *pedagogical* script – one LLM call per row, no batching, no
caching.  Good for learning, not for production.

Run on EC2:  uv run python src/langgraph_bedrock/07_sentiment_analysis.py
"""

import csv
import os
from pathlib import Path

from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage, SystemMessage

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-5")
REGION = os.getenv("AWS_REGION", "us-east-1")
DATA_PATH = Path(__file__).parent / "sentiment_dataset.csv"

VALID_LABELS = {"very_negative", "negative", "neutral", "positive", "very_positive"}

SYSTEM_PROMPT = """\
You are a sentiment classifier.  Given a piece of text, reply with exactly one
label from this list:

  very_negative, negative, neutral, positive, very_positive

Rules:
- Output ONLY the label, nothing else – no explanation, no punctuation.
- If you are unsure, pick the closest match.\
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_dataset(path: Path) -> list[dict]:
    """Return a list of dicts with keys: id, text, label."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classify(llm, text: str) -> str:
    """Ask the LLM to label a single piece of text."""
    response = llm.invoke([
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(text),
    ])
    return response.text.strip().lower()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    llm = ChatBedrockConverse(model=MODEL_ID, region_name=REGION)
    rows = load_dataset(DATA_PATH)

    correct = 0
    total = 0
    errors: list[dict] = []

    for row in rows:
        row_id = row["id"]
        text = row["text"]
        true_label = row["label"]

        predicted = classify(llm, text)

        # Warn if the model returned something unexpected.
        if predicted not in VALID_LABELS:
            print(f"  [!] Row {row_id}: unexpected label '{predicted}' (true: {true_label})")

        is_correct = predicted == true_label
        total += 1
        if is_correct:
            correct += 1
        else:
            errors.append({"id": row_id, "text": text, "true": true_label, "predicted": predicted})

        status = "OK" if is_correct else "MISS"
        print(f"  [{status}] {row_id:>3}  true={true_label:<15} pred={predicted:<15}  {text[:60]}")

    # --- Summary ---
    print("\n" + "=" * 60)
    print(f"Accuracy: {correct}/{total} ({correct / total:.1%})")
    print(f"Errors:   {len(errors)}")

    if errors:
        print("\nMisclassified examples:")
        for e in errors:
            print(f"  id={e['id']}  true={e['true']:<15} pred={e['predicted']:<15}  {e['text'][:70]}")


if __name__ == "__main__":
    main()
