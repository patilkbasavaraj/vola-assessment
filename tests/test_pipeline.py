import json

import pytest
from langchain_core.messages import AIMessage

from app.llm import OpenRouterLLM
from app.pipeline import TransactionRAGPipeline
from main import TEST_QUERIES
from tests.conftest import JOSE, MARCUS, SARAH


def test_known_numbers_last_month(pipeline):
    op = pipeline.run(JOSE, TEST_QUERIES[0])["data_summary"]["operations"][0]
    assert op["total"] == 3099
    assert op["items"][0] == {"name": "HOUSING", "amount": 2122, "share_pct": 68}


def test_all_queries_run_without_errors(pipeline):
    for user in (JOSE, SARAH, MARCUS):
        for query in TEST_QUERIES:
            assert "internal_error" not in pipeline.run(user, query)["guardrail_flags"]


def test_no_data_explains_why(pipeline):
    result = pipeline.run(JOSE, TEST_QUERIES[5])
    assert "no_data" in result["guardrail_flags"]
    assert "May 2025" in result["response"]


def test_full_report_has_four_charts(pipeline):
    assert len(pipeline.run(JOSE, TEST_QUERIES[4])["visualizations"]) == 4


def test_second_request_is_a_cache_hit(pipeline):
    assert pipeline.run(JOSE, "Am I saving money?")["cache_hit"] is False
    assert pipeline.run(JOSE, "Am I saving money?")["cache_hit"] is True
    assert pipeline.run(MARCUS, "Am I saving money?")["cache_hit"] is False  # separate per user


def test_invalid_user(pipeline):
    assert pipeline.run("usr_nobody", "Am I saving?")["error"]["code"] == "invalid_user_id"


def test_results_only_contain_own_merchants(pipeline, df):
    own = set(df[df.user_id == MARCUS].merchant_name)
    others = set(df.merchant_name) - own
    text = json.dumps(pipeline.run(MARCUS, TEST_QUERIES[4])["data_summary"])
    assert not [m for m in others if f'"{m}"' in text]


# ---------- real-LLM path, with a fake model ----------
class FakeModel:
    """Behaves like a LangChain chat model and returns the given replies one by one."""

    def __init__(self, replies):
        self.replies = replies
        self.seen = []  # what the model received on each call

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, config=None):
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def tool_message(name, args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "1"}])


def broken_message():
    return AIMessage(content="", invalid_tool_calls=[
        {"name": "plot_category_breakdown", "args": "{broken", "id": "1", "error": None}])


def build(df, settings, replies):
    settings.mock = False
    model = FakeModel(replies)
    pipeline = TransactionRAGPipeline(df, settings,
                                      OpenRouterLLM(settings, lambda name, limit: model))
    pipeline.model = model
    return pipeline


def test_llm_tool_call_and_answer(df, settings):
    p = build(df, settings, [
        tool_message("plot_category_breakdown", {"period": "last_month", "user_id": SARAH}),
        AIMessage(content="You spent $3,099 in November 2025, mostly on HOUSING ($2,122).")])
    result = p.run(JOSE, TEST_QUERIES[0])
    assert result["guardrail_flags"] == []
    assert JOSE in result["visualizations"][0]  # the model's user_id was ignored


def test_llm_invented_number_is_replaced(df, settings):
    p = build(df, settings, [tool_message("plot_category_breakdown", {"period": "last_month"}),
                             AIMessage(content="You spent $9,999 last month.")])
    result = p.run(JOSE, TEST_QUERIES[0])
    assert "ungrounded_numbers_replaced" in result["guardrail_flags"]
    assert "9,999" not in result["response"]


@pytest.mark.parametrize("bad", [broken_message(), tool_message("delete_everything", {})])
def test_broken_tool_call_retries_then_falls_back(df, settings, bad):
    p = build(df, settings, [bad, bad])
    result = p.run(JOSE, TEST_QUERIES[0])
    assert result["guardrail_flags"].count("malformed_tool_call") == 2
    assert "llm_fallback" in result["guardrail_flags"] and result["visualizations"]


def test_llm_down_uses_fallback_and_opens_breaker(df, settings):
    p = build(df, settings, [TimeoutError()] * 100)
    for _ in range(3):
        assert "llm_fallback" in p.run(JOSE, "Am I saving money?")["guardrail_flags"]
    assert "circuit_open" in p.run(JOSE, "Am I saving money?")["guardrail_flags"]


# ---------- ReAct loop ----------
def test_agent_observes_results_and_can_act_again(df, settings):
    p = build(df, settings, [
        tool_message("plot_income_vs_expense", {}),
        tool_message("plot_category_breakdown", {"period": "last_month"}),
        AIMessage(content="<think>private</think>You spent $3,099 in November 2025.")])
    result = p.run(JOSE, "Am I saving money, and where did it go last month?")
    assert result["guardrail_flags"] == [] and len(result["visualizations"]) == 2
    assert "private" not in result["response"]
    observation = p.model.seen[1][-1]  # the second call ends with the first tool's result
    assert observation.type == "tool" and "17276" in observation.content
    assert "chart" not in json.loads(observation.content)


def test_loop_stops_at_the_step_limit(df, settings):
    p = build(df, settings, [tool_message("plot_income_vs_expense", {}) for _ in range(10)])
    result = p.run(JOSE, "Am I saving money?")
    assert "step_limit" in result["guardrail_flags"] and len(p.model.seen) == 4
    assert result["visualizations"] and len(result["visualizations"]) == 1


def test_model_failing_after_a_tool_still_answers(df, settings):
    p = build(df, settings, [tool_message("plot_income_vs_expense", {})] + [TimeoutError()] * 4)
    result = p.run(JOSE, "Am I saving money?")
    assert "llm_fallback" in result["guardrail_flags"] and "$17,276" in result["response"]
    assert result["response"].count("$17,276") == 1  # no repeated sentences


def test_viz_state_remembers_chart_axes_and_filters(pipeline):
    pipeline.run(JOSE, "Show me my food spending")
    state = pipeline.cache.get(f"user:{JOSE}:viz_state")
    assert state["chart"] == "plot_top_subcategories" and state["y_axis"] == "subcategory"
    assert state["x_axis"] and state["period"] and state["filter"] == "food spend"


@pytest.mark.parametrize("question, months", [
    ("Give me my last 2 months spending", 2), ("Show my spending for the last 3 months", 3),
    ("What did I spend in the last four months?", 4), ("My spending in the past 5 months", 5),
    ("Show my last 4 months", 4), ("Am I saving money over the last 2 months?", 2),
    ("Show my spending trend for the last 4 months", 4), ("How much on food in the last 7 months?", 7),
    ("What did I spend from July to September?", 3), ("Spending in the last 24 months", 8),
])
def test_any_period_works(pipeline, question, months):
    result = pipeline.run(JOSE, question)
    assert result["guardrail_flags"] == [], result
    assert result["visualizations"]
    assert result["data_summary"]["operations"][0]["month_count"] == months


def test_model_can_ask_for_any_period_and_say_how_long(df, settings):
    p = build(df, settings, [
        tool_message("plot_category_breakdown", {"period": "last_4_months"}),
        AIMessage(content="Over the last 4 months most of your money went on HOUSING.")])
    result = p.run(JOSE, "Where did my money go in the last 4 months?")
    assert result["guardrail_flags"] == []
    assert "September 2025 to December 2025" == result["data_summary"]["operations"][0]["period"]


@pytest.mark.parametrize("bad", ["last_0_months", "yesterday", "2025-13", "2025-09_to_2025-07"])
def test_invalid_period_is_rejected(pipeline, bad):
    with pytest.raises(ValueError):
        pipeline.user_tools(JOSE).run("plot_category_breakdown", {"period": bad})


@pytest.mark.parametrize("question, expected", [
    ("How much did I pay Netflix in the last 3 months?", "Netflix spend"),
    ("How much on coffee?", "coffee spend"),
    ("How much is my salary?", "you received"),
    ("Am I broke?", "you received"),
    ("Show spending from September to July", "July 2025 to September 2025"),
    ("Compare October and November", "rose from"),
    ("What did I spend last week?", "whole months"),
    ("last 12 months", "May 2025 to December 2025"),
])
def test_demo_style_questions(pipeline, question, expected):
    result = pipeline.run(JOSE, question)
    assert expected in result["response"]
    assert "internal_error" not in result["guardrail_flags"]
