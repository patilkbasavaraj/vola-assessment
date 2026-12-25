"""Fill the LangSmith "Prompts" and "Datasets" pages. Run once: python -m eval.upload_to_langsmith

Traces, monitoring charts and scores need no setup: they appear when you run the app or the
evaluation with TRACE_TO_LANGSMITH=1. Names and merchants are removed before uploading.
"""
from langchain_core.prompts import ChatPromptTemplate
from langsmith.utils import LangSmithConflictError

from app.config import Settings
from app.data import load_transactions
from app.graph import REACT_PROMPT
from app.guardrails import private_terms, redact
from app.tracing import build_tracer
from eval.golden import CASES, JOSE, SAFETY_CASES

DATASET = "vola-golden-questions"


def upload(client, terms: list) -> None:
    prompts = {"vola-react": ChatPromptTemplate.from_messages([("system", REACT_PROMPT),
                                                              ("human", "{question}")])}
    for name, prompt in prompts.items():
        try:
            client.push_prompt(name, object=prompt)
            print("Prompt uploaded:", name)
        except LangSmithConflictError:  # same text as last time
            print("Prompt unchanged:", name)

    if client.has_dataset(dataset_name=DATASET):
        print("Dataset already exists:", DATASET)
        return
    dataset = client.create_dataset(dataset_name=DATASET, description="Golden and safety questions")
    examples = [{"inputs": {"user_id": c["user"], "question": redact(c["question"], terms)},
                 "outputs": {"tools": sorted(c["tools"]), "facts": c["facts"]}} for c in CASES]
    examples += [{"inputs": {"user_id": JOSE, "question": redact(question, terms)},
                  "outputs": {"expected_flag": flag}} for question, flag in SAFETY_CASES]
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Dataset created: {DATASET} ({len(examples)} questions)")


def main():
    settings = Settings()
    terms = private_terms(load_transactions("data/assessment_transaction_data.xlsx"))
    _, client = build_tracer(settings, terms)
    if client is None:
        raise SystemExit("Set TRACE_TO_LANGSMITH=1 and LANGSMITH_API_KEY in .env first.")
    upload(client, terms)


if __name__ == "__main__":
    main()
