"""Production sentiment analysis with Amazon Bedrock.

Same task as ``07_sentiment_analysis.py`` – classify 100 reviews – but with
the changes you would make before shipping to production:

    1. Structured output   – Pydantic model instead of parsing raw text.
    2. Batched concurrency  – ``llm.batch()`` instead of a sequential for-loop.
    3. Automatic retries    – ``max_retries`` on the Bedrock client.
    4. LLM-level caching    – ``InMemoryCache`` so duplicate texts are not re-sent.
    5. Logging              – ``logging`` module instead of bare ``print()``.
    6. Results on disk      – predictions saved to a JSON file for later analysis.

Each deviation from the pedagogical script is marked with a "# PROD:" comment.

Run on EC2:  uv run python src/langgraph_bedrock/07_sentiment_analysis_prod.py
"""

import csv
import json
import logging                                        # PROD: logging instead of print()
import os
import time
from enum import Enum
from pathlib import Path

from langchain_aws import ChatBedrockConverse
from langchain_core.caches import InMemoryCache       # PROD: LLM-level caching
from langchain_core.globals import set_llm_cache       # PROD: activate the cache globally
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field                  # PROD: structured output via Pydantic

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-5")
REGION = os.getenv("AWS_REGION", "us-east-1")
DATA_PATH = Path(__file__).parent / "sentiment_dataset.csv"
RESULTS_PATH = Path(__file__).parent / "sentiment_results.json"  # PROD: persist results

# PROD: how many Bedrock calls to run in parallel (tune for your account's
# throttling limits; Bedrock defaults vary by model and account tier).
MAX_CONCURRENCY = 5

LOG = logging.getLogger("sentiment")                   # PROD: named logger

SYSTEM_PROMPT = """\
You are a sentiment classifier.  Given a piece of text, reply with exactly one
label from this list:

  very_negative, negative, neutral, positive, very_positive

Rules:
- Output ONLY the label, nothing else – no explanation, no punctuation.
- If you are unsure, pick the closest match.\
"""

# ---------------------------------------------------------------------------
# PROD: Structured output – the LLM must return valid JSON matching this schema
# instead of free-form text that we hope looks like a label.
# ---------------------------------------------------------------------------


class Sentiment(str, Enum):
    """The five allowed sentiment labels."""
    very_negative = "very_negative"
    negative = "negative"
    neutral = "neutral"
    positive = "positive"
    very_positive = "very_positive"


class SentimentResult(BaseModel):
    """Schema the LLM must conform to (enforced by Bedrock tool-calling)."""
    label: Sentiment = Field(description="The sentiment label for the text.")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_dataset(path: Path) -> list[dict]:
    """Return a list of dicts with keys: id, text, label."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# PROD: save results as JSON so they survive process restarts and can be
# consumed by downstream systems.
def save_results(results: list[dict], path: Path) -> None:
    """Write prediction results to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    LOG.info("Results saved to %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
    )

    # PROD: enable an in-memory LLM cache – identical prompts (e.g. duplicate
    # review texts) are served from cache instead of making a new API call.
    set_llm_cache(InMemoryCache())

    # PROD: max_retries tells botocore to retry throttled / transient-error
    # requests automatically instead of crashing on the first 429.
    llm = ChatBedrockConverse(model=MODEL_ID, region_name=REGION, max_retries=3)

    # PROD: with_structured_output wraps the LLM so it returns a Pydantic
    # object (SentimentResult) instead of raw text.  This guarantees the
    # output is a valid label – no string parsing, no "unexpected label" edge
    # case.
    structured_llm = llm.with_structured_output(SentimentResult)

    rows = load_dataset(DATA_PATH)
    LOG.info("Loaded %d rows from %s", len(rows), DATA_PATH)

    # PROD: build all message lists up-front so we can call llm.batch() once,
    # instead of one invoke() per row.
    inputs = [
        [SystemMessage(SYSTEM_PROMPT), HumanMessage(row["text"])]
        for row in rows
    ]

    # PROD: batch() sends requests concurrently using a thread-pool.
    # max_concurrency caps how many parallel Bedrock calls are in flight at
    # once, preventing throttling on your account.
    start = time.perf_counter()
    predictions: list[SentimentResult] = structured_llm.batch(
        inputs,
        config={"max_concurrency": MAX_CONCURRENCY},
    )
    elapsed = time.perf_counter() - start              # PROD: measure wall-clock time
    LOG.info("Classified %d rows in %.1fs (%.1f rows/s)",
             len(rows), elapsed, len(rows) / elapsed)

    # --- Evaluate & collect results ---
    correct = 0
    total = 0
    all_results: list[dict] = []

    for row, pred in zip(rows, predictions):
        row_id = row["id"]
        text = row["text"]
        true_label = row["label"]
        # PROD: access the label via the Pydantic model's .value
        # instead of stripping / lowercasing raw text.
        predicted = pred.label.value

        is_correct = predicted == true_label
        total += 1
        if is_correct:
            correct += 1

        status = "OK" if is_correct else "MISS"
        LOG.info("[%s] %3s  true=%-15s pred=%-15s  %.60s",
                 status, row_id, true_label, predicted, text)

        # PROD: collect every prediction for the JSON results file.
        all_results.append({
            "id": row_id,
            "text": text,
            "true_label": true_label,
            "predicted_label": predicted,
            "correct": is_correct,
        })

    # --- Summary ---
    accuracy = correct / total
    LOG.info("=" * 60)
    LOG.info("Accuracy: %d/%d (%.1f%%)", correct, total, accuracy * 100)
    LOG.info("Errors:   %d", total - correct)

    errors = [r for r in all_results if not r["correct"]]
    if errors:
        LOG.info("Misclassified examples:")
        for e in errors:
            LOG.info("  id=%s  true=%-15s pred=%-15s  %.70s",
                     e["id"], e["true_label"], e["predicted_label"], e["text"])

    # PROD: persist to disk.
    save_results(all_results, RESULTS_PATH)


if __name__ == "__main__":
    main()
