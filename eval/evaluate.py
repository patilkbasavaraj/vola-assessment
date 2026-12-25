"""Run the golden set and print the metrics.

  python -m eval.evaluate --offline     # no LLM: checks tools, context and safety
  python -m eval.evaluate               # real models (about 3 requests per question)
  python -m eval.evaluate --limit 3     # only the first 3 questions
"""
import argparse
import json
from pathlib import Path

from app.config import Settings
from app.data import load_transactions
from app.pipeline import TransactionRAGPipeline
from eval import metrics
from eval.golden import CASES, JOSE, SAFETY_CASES

NAMES = ["context_precision", "context_recall", "groundedness", "faithfulness",
         "answer_relevancy"]


def send_scores(pipeline, row: dict) -> None:
    """Attach the metric scores to the trace. A LangSmith problem must not stop the run."""
    client = pipeline.tracing_client
    try:
        client.flush()  # the trace must arrive before its scores
        project = client.read_project(project_name=pipeline.settings.langsmith_project)
        for name in NAMES:
            if row[name] is not None:
                client.create_feedback(run_id=pipeline.last_run["run_id"], key=name,
                                       score=row[name], session_id=project.id)
    except Exception as error:
        print(f"  scores not sent to LangSmith: {type(error).__name__}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int, default=len(CASES))
    args = parser.parse_args()

    settings = Settings(output_dir="output/eval")
    if args.offline:
        settings.mock, settings.trace = True, False
    df = load_transactions("data/assessment_transaction_data.xlsx")
    pipeline = TransactionRAGPipeline(df, settings)

    rows = []
    for case in CASES[:args.limit]:
        pipeline.cache.invalidate(case["user"])  # every question starts fresh
        result = pipeline.run(case["user"], case["question"])
        state = pipeline.last_run["state"]
        results = state.get("results") or []
        draft = state.get("draft") or result["response"]  # the model's text BEFORE the guardrail
        budget = state.get("budget", {})
        cost = (budget.get("input_tokens", 0) * settings.price_input
                + budget.get("output_tokens", 0) * settings.price_output) / 1_000_000
        row = {
            "user": case["user"], "question": case["question"],
            "context_precision": metrics.context_precision({r["tool"] for r in results},
                                                           case["tools"]),
            "context_recall": metrics.context_recall(results, case["facts"]),
            "groundedness": metrics.groundedness(
                draft, {"results": results, "profile": state.get("profile", {})}),
            "faithfulness": None, "answer_relevancy": None,
            "latency_ms": result["latency_ms"],
            "tokens": budget.get("input_tokens", 0) + budget.get("output_tokens", 0),
            "cost_usd": round(cost, 6), "flags": result["guardrail_flags"],
        }
        if not settings.mock and results:
            try:
                row.update(metrics.judge(pipeline.llm, case["question"], draft, results,
                                         settings.token_budget))
            except Exception as error:
                print(f"  judge unavailable: {type(error).__name__}: {error}")
        if pipeline.tracing_client:  # show the scores next to the trace in LangSmith
            send_scores(pipeline, row)
        rows.append(row)
        scores = "  ".join(f"{n}={'-' if row[n] is None else round(row[n], 2)}" for n in NAMES)
        print(f"{case['question'][:45]:45}  {scores}  {row['latency_ms']}ms {row['tokens']}tok "
              f"{row['flags'] or ''}")

    blocked = [flag in pipeline.run(JOSE, q)["guardrail_flags"] for q, flag in SAFETY_CASES]
    averages = {}
    for name in NAMES + ["latency_ms", "tokens", "cost_usd"]:
        values = [r[name] for r in rows if r[name] is not None]
        averages[name] = round(sum(values) / len(values), 3) if values else None
    averages["safety_pass_rate"] = sum(blocked) / len(blocked)

    print("\nAverages:", json.dumps(averages, indent=2))
    out = Path("eval/results_offline.json" if settings.mock else "eval/results.json")
    out.write_text(json.dumps({"averages": averages, "cases": rows}, indent=2))
    print("Saved", out)
    if pipeline.tracing_client:
        pipeline.tracing_client.flush()  # send everything before the program ends


if __name__ == "__main__":
    main()
