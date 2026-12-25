"""The workflow as a LangGraph state graph.

The agent follows ReAct (Reason + Act): it thinks, calls a tool, observes the result, then
either calls another tool or gives the final answer.

State  = a dictionary that moves through the graph.
Node   = a function that reads the state and returns only what it changes.
Edge   = which node runs next. A conditional edge chooses based on the state.

The state holds no DataFrame, so no raw transactions are copied into traces.
"""
import json
import operator
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app import guardrails, planner
from app.llm import LLMUnavailable
from app.tools import tool_schemas

MAX_TOOL_CALLS = 4  # tools in one step
MAX_STEPS = 3       # rounds of tool use before the answer is forced

REACT_PROMPT = """You are a personal finance assistant for ONE user. Work as a ReAct agent.

Think step by step, privately:
1. What exactly is the user asking? Which period, month and category?
2. Which tool gives those numbers or that chart?
3. After each tool result, is the question fully answered? If not, what is still missing?

Act: call tools to get numbers and charts. Never calculate or guess numbers yourself. With
each tool call, write one short sentence saying why.
Observe: read the tool results. Call another tool only if something is still missing, and
never repeat a call. You have at most {max_steps} rounds of tool use.

Before the final answer, check silently that every number is copied from a tool result, that
any "rose", "fell", "more" or "less" matches those numbers, and that the question is answered.

Final answer: only the answer, never your reasoning. One clear paragraph of 3 or 4 sentences,
at most 120 words, in plain English. Use ONLY the numbers, months and names in the results. Do
not add, subtract, estimate or round. Write months like "November 2025" and money like $1,250.
If the data is not enough, say so. Do not describe the rolling average; the chart shows it.

Today is {today}. "last_month" is the month before today's month.
Use exactly the period the user asks for: last_N_months for any N (last 2 months is
last_2_months), one month as YYYY-MM, a range as YYYY-MM_to_YYYY-MM, or all. If they give no
period, use the tool's default.
For questions about merchants or shops, use query_transactions with operation=by_merchant.
For a broad question such as a full report, call three or four chart tools.
Parent categories: {categories}. Data columns: transaction_date, transaction_amount
(positive = spending, negative = income), subcategory, parent, merchant_name.
User profile: {profile}
Last chart shown: {viz_state}
Earlier questions from this user: {history}"""


def clean_reply(text) -> str:
    """Some models put their reasoning in <think> tags. The user must not see it."""
    return re.sub(r"(?s)<think>.*?</think>", "", text or "").strip()


class AgentState(TypedDict, total=False):
    user_id: str
    prompt: str
    flags: Annotated[list, operator.add]  # each node ADDS its flags to the list
    profile: dict
    cache_hit: bool
    budget: dict            # tokens left and tokens used
    messages: list          # the ReAct conversation: prompt, tool calls, observations
    thoughts: list          # the agent's short reasons (seen in traces, never by the user)
    tool_calls: list        # what the agent asked for in this step
    results: list           # computed by the tools = the "retrieved context"
    steps: int              # rounds of tool use so far
    errors: int             # broken tool calls, for the one retry
    draft: str              # the text before the output guardrail
    response: str
    next: str               # used by the conditional edges


def build_graph(pipeline):
    """Wire the nodes and edges. `pipeline` gives access to data, cache, LLM and settings."""
    s = pipeline.settings

    # ---------- nodes ----------
    def load_user(state):
        if pipeline.user_rows(state["user_id"]).empty:
            return {"response": "I couldn't find that user ID.", "flags": ["invalid_user_id"],
                    "next": "stop"}
        return {"next": "go"}

    def input_guard(state):
        user_id = state["user_id"]
        prompt, flags, blocked = guardrails.check_input(
            state["prompt"], user_id, pipeline.other_names(user_id), pipeline.topic_words(user_id),
            bool(pipeline.cache.get(f"user:{user_id}:query_history")), s.max_prompt_chars)
        if blocked:
            return {"flags": flags, "response": guardrails.MESSAGES[blocked], "next": "stop"}
        return {"flags": flags, "prompt": prompt, "next": "go"}

    def load_profile(state):
        profile, hit = pipeline.profile(state["user_id"])
        safe = {k: v for k, v in profile.items() if k != "name"}  # name never goes to the LLM
        return {"profile": safe, "cache_hit": hit}

    def check_coverage(state):
        rows = pipeline.user_rows(state["user_id"])
        unknown = guardrails.cannot_answer(state["prompt"], set(rows["transaction_date"].dt.year),
                                           state["profile"]["date_range"])
        if unknown:  # confidence gating: say so instead of guessing
            return {"flags": [unknown[0]], "response": unknown[1], "next": "stop"}
        return {"next": "go"}

    def agent(state, config: RunnableConfig):
        """Reason: the model reads the question and observations, then acts or answers."""
        if s.mock:
            return {"next": "rules"}
        messages = state.get("messages") or first_messages(state)
        budget = dict(state["budget"])
        try:
            reply = pipeline.llm.chat(messages, budget, tool_schemas(), config)
        except LLMUnavailable as error:
            return give_up(state, [str(error)])
        if reply.invalid_tool_calls:  # broken JSON
            update = retry_or_give_up(state)
            return {**update, "budget": budget, "messages": messages}

        update = {"budget": budget}
        if not reply.tool_calls:  # final answer
            text = clean_reply(reply.content)
            return {**update, "draft": text, "results": state.get("results", []),
                    "next": "answer"}
        if state.get("steps", 0) >= MAX_STEPS:  # still asking for tools: stop the loop
            return {**update, **give_up(state, ["step_limit"])}

        calls = reply.tool_calls[:MAX_TOOL_CALLS]
        thought = clean_reply(reply.content)
        return {**update, "tool_calls": calls, "next": "tools",
                "thoughts": state.get("thoughts", []) + ([thought] if thought else []),
                "messages": messages + [AIMessage(content=reply.content or "", tool_calls=calls)]}

    def give_up(state, flags):
        """The model cannot finish, so the rule planner answers from a clean start. Mixing in
        the model's half-finished tool results would give repeated, muddled sentences."""
        return {"flags": flags, "next": "rules"}

    def retry_or_give_up(state):
        """A broken tool call is retried once."""
        errors = state.get("errors", 0) + 1
        if errors < 2:
            return {"errors": errors, "flags": ["malformed_tool_call"], "next": "retry"}
        return {**give_up(state, ["malformed_tool_call"]), "errors": errors}

    def first_messages(state):
        """Build the prompt. Drop the oldest history first if it is too big."""
        user_id = state["user_id"]
        history = list(pipeline.cache.get(f"user:{user_id}:query_history") or [])
        viz_state = pipeline.cache.get(f"user:{user_id}:viz_state")
        while True:
            system = REACT_PROMPT.format(
                max_steps=MAX_STEPS, today=pipeline.today.date(),
                categories=", ".join(pipeline.parents), profile=json.dumps(state["profile"]),
                viz_state=json.dumps(viz_state), history=json.dumps(history))
            if len(system) // 4 <= s.token_budget // 3 or not history:
                return [SystemMessage(content=system), HumanMessage(content=state["prompt"])]
            history.pop(0)

    def run_tools(state):
        """Act and observe: run the tools on this user's rows and hand back the results."""
        tools = pipeline.user_tools(state["user_id"])
        try:
            outputs = [tools.run(c["name"], c["args"]) for c in state["tool_calls"]]
        except (ValueError, TypeError):  # unknown tool or bad input
            update = retry_or_give_up(state)
            # forget the bad call, so the retry starts from a valid conversation
            return {**update, "messages": state["messages"][:-1]}

        results = list(state.get("results", []))
        observations = []
        for call, output in zip(state["tool_calls"], outputs):
            if output not in results:  # the same chart is not listed twice
                results.append(output)
            seen = {k: v for k, v in output.items() if k != "chart"}  # no file paths
            observations.append(ToolMessage(content=json.dumps(seen), tool_call_id=call["id"]))
        if all(r.get("empty") for r in results):  # nothing to reason about
            return {"results": results, "draft": planner.write_answer(results),
                    "flags": ["no_data"], "next": "no_data"}
        return {"results": results, "steps": state.get("steps", 0) + 1,
                "messages": state["messages"] + observations, "next": "observe"}

    def rules(state):
        """Fallback (and mock mode): plain rules choose the tools."""
        tools = pipeline.user_tools(state["user_id"])
        mine = pipeline.user_rows(state["user_id"])
        calls = planner.plan(state["prompt"], pipeline.today.year,
                             mine["merchant_name"].unique(), set(mine["subcategory"]))
        results = [tools.run(name, args) for name, args in calls]
        return {"results": results, "flags": [] if s.mock else ["llm_fallback"]}

    def write_answer(state):
        """Turn the rule planner's results into sentences."""
        results = state["results"]
        text = planner.write_answer(results)
        if all(r.get("empty") for r in results):
            return {"draft": text, "flags": ["no_data"], "next": "no_data"}
        return {"draft": text, "next": "check"}

    def no_data_answer(state):
        """The message for an empty result is fixed text, so it needs no output check."""
        return {"response": state["draft"]}

    def output_guard(state):
        """Replace the text if it is empty, offensive or has numbers that were not computed."""
        results, text = state.get("results", []), state.get("draft")
        safe = planner.write_answer(results) if results else (
            "I don't have enough data to answer that reliably. Try asking about your spending, "
            "income or savings.")
        if not text:
            return {"response": safe}
        if guardrails.is_toxic(text):
            return {"response": safe, "flags": ["toxic_output_replaced"]}
        if guardrails.ungrounded_values(text, {"profile": state["profile"], "results": results}):
            return {"response": safe, "flags": ["ungrounded_numbers_replaced"]}
        return {"response": text}

    def remember(state):
        pipeline.remember(state["user_id"], state["prompt"], state["response"], state["results"])
        return {}

    # ---------- edges ----------
    graph = StateGraph(AgentState)
    for node in (load_user, input_guard, load_profile, check_coverage, agent, run_tools, rules,
                 write_answer, no_data_answer, output_guard, remember):
        graph.add_node(node.__name__, node)

    def route(state):
        return state["next"]

    graph.add_edge(START, "load_user")
    graph.add_conditional_edges("load_user", route, {"go": "input_guard", "stop": END})
    graph.add_conditional_edges("input_guard", route, {"go": "load_profile", "stop": END})
    graph.add_edge("load_profile", "check_coverage")
    graph.add_conditional_edges("check_coverage", route, {"go": "agent", "stop": END})
    graph.add_conditional_edges("agent", route, {"tools": "run_tools", "answer": "output_guard",
                                                 "retry": "agent", "rules": "rules"})
    graph.add_conditional_edges("run_tools", route, {"observe": "agent", "retry": "agent",
                                                     "no_data": "no_data_answer",
                                                     "rules": "rules"})
    graph.add_edge("rules", "write_answer")
    graph.add_conditional_edges("write_answer", route, {"check": "output_guard",
                                                        "no_data": "no_data_answer"})
    graph.add_edge("no_data_answer", "remember")
    graph.add_edge("output_guard", "remember")
    graph.add_edge("remember", END)
    return graph.compile()
