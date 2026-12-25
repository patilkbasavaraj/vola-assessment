"""Create the prompt, dataset and an experiment in LangSmith.

  python -m eval.experiment          # rule planner: no LLM requests
  python -m eval.experiment --real   # real models (about 3 requests per question)

The experiment appears under Datasets & Experiments -> vola-golden-questions.
"""
import argparse

from langsmith import tracing_context

from app.config import Settings
from app.data import load_transactions
from app.guardrails import private_terms, redact
from app.pipeline import TransactionRAGPipeline
from app.tracing import build_tracer
from eval import metrics
from eval.golden import CASES, SAFETY_CASES
from eval.upload_to_langsmith import DATASET, upload


def make_target(pipeline, terms: list):
    """The function LangSmith calls once for every question in the dataset."""
    # The dataset has names removed, so look up the original wording before running it
    originals = {redact(q, terms): q for q in [c["question"] for c in CASES]
                 + [q for q, _ in SAFETY_CASES]}
    golden = {(c["user"], c["question"]): c for c in CASES}

    def target(inputs: dict) -> dict:
        user, question = inputs["user_id"], originals.get(inputs["question"], inputs["question"])
        pipeline.cache.invalidate(user)  # every question starts fresh
        with tracing_context(enabled=False):  # only the redacted outputs below are recorded
            result = pipeline.run(user, question)
        state = pipeline.last_run["state"]
        results = state.get("results") or []
        outputs = {"response": redact(result["response"], terms),
                   "flags": result["guardrail_flags"]}
        case = golden.get((user, question))
        if case:
            draft = state.get("draft") or result["response"]
            outputs["context_precision"] = metrics.context_precision(
                {r["tool"] for r in results}, case["tools"])
            outputs["context_recall"] = metrics.context_recall(results, case["facts"])
            outputs["groundedness"] = metrics.groundedness(
                draft, {"results": results, "profile": state.get("profile", {})})
        return outputs

    return target


def score(name: str):
    """One column in the experiment table. Empty when the metric does not apply."""
    def evaluator(run, example):
        return {"key": name, "score": (run.outputs or {}).get(name)}
    return evaluator


def safety_pass(run, example):
    expected = (example.outputs or {}).get("expected_flag")
    passed = None if expected is None else int(expected in (run.outputs or {}).get("flags", []))
    return {"key": "safety_pass", "score": passed}


EVALUATORS = [score("context_precision"), score("context_recall"), score("groundedness"),
              safety_pass]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()

    df = load_transactions("data/assessment_transaction_data.xlsx")
    terms = private_terms(df)
    _, client = build_tracer(Settings(trace=True), terms)
    if client is None:
        raise SystemExit("Set LANGSMITH_API_KEY in .env first.")
    upload(client, terms)

    settings = Settings(output_dir="output/eval", trace=False, mock=not args.real)
    pipeline = TransactionRAGPipeline(df, settings)
    client.evaluate(make_target(pipeline, terms), data=DATASET, evaluators=EVALUATORS,
                    experiment_prefix="vola-real" if args.real else "vola-rules",
                    max_concurrency=0)  # one at a time: the cache is not thread-safe
    client.flush()
    print("Done. Open your dataset:", client.read_dataset(dataset_name=DATASET).url)


if __name__ == "__main__":
    main()
