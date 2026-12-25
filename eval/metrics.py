"""RAG-style metrics, adapted to tabular data: the 'context' is what the tools returned.

context_precision  share of the tools called that were needed
context_recall     share of the needed facts that are in the retrieved context
groundedness       share of numbers in the model's text that exist in the context (by code)
faithfulness       does the context support what the sentences SAY? (LLM judge)
answer_relevancy   does the answer address the question? (LLM judge)
"""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app import guardrails

JUDGE_PROMPT = """You are a strict evaluator. Compare the ANSWER with the CONTEXT and QUESTION.
faithfulness: 0 to 1, the share of claims in the answer that the context supports. A wrong
direction (saying a rise is a fall) or wrong comparison is unsupported.
answer_relevancy: 0 to 1, how directly and completely the answer addresses the question.
Reply with JSON only: {"faithfulness": 0.0, "answer_relevancy": 0.0}"""


def context_precision(called: set, expected: set) -> float:
    return len(called & expected) / len(called) if called else float(not expected)


def _numbers(value) -> set:
    if isinstance(value, dict):
        return set().union(set(), *[_numbers(v) for v in value.values()])
    if isinstance(value, list):
        return set().union(set(), *[_numbers(v) for v in value])
    return {abs(value)} if isinstance(value, (int, float)) and not isinstance(value, bool) else set()


def context_recall(results: list, facts: list) -> float:
    if not facts:
        return 1.0
    found = _numbers(results)
    return sum(f in found for f in facts) / len(facts)


def groundedness(answer: str, context: dict) -> float:
    without_years = re.sub(r"\b20\d\d(-\d\d)*\b", " ", answer)
    total = len(re.findall(r"\d[\d,]*", without_years))
    if total == 0:
        return 1.0
    bad = len(guardrails.ungrounded_values(answer, context))
    return max(0.0, 1 - bad / total)


def judge(llm, question: str, answer: str, results: list, budget: int) -> dict:
    """Ask a second model to score the answer. Raises if it cannot."""
    clean = [{k: v for k, v in r.items() if k != "chart"} for r in results]
    messages = [SystemMessage(content=JUDGE_PROMPT), HumanMessage(
        content=f"QUESTION: {question}\nCONTEXT: {json.dumps(clean)}\nANSWER: {answer}")]
    # The fallback model judges, so the main model does not mark its own work
    reply = llm.chat(messages, {"left": budget}, models=(llm.s.fallback_model,))
    scores = json.loads(re.search(r"\{.*\}", reply.content, re.S)[0])
    return {k: min(1.0, max(0.0, float(scores[k]))) for k in ("faithfulness", "answer_relevancy")}
