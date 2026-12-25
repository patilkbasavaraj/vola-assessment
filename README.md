# Transaction analysis assistant (tabular agentic pipeline)

Give it a `user_id` and a question. It calculates on that user's transactions only and returns a
written answer, charts and safety flags.

## Setup (Mac)
Needs Python 3.10 or later.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env          # add your OpenRouter key and set MOCK_LLM=0 for the real model
The data file is not in the repository. Before running the app or the tests:

    mkdir -p data
    cp /path/to/assessment_transaction_data.xlsx data/

## Run
    python main.py --user usr_a1b2c3d4 --prompt "Am I saving money?"
    python main.py --chat --user usr_a1b2c3d4
    python main.py --all          # 8 test queries for two users, saved in output/
    pytest                        # runs offline, no key needed
    streamlit run streamlit_app.py   # demo screen: upload the Excel file and ask questions
    python main.py --graph        # print the workflow as a Mermaid diagram
    python -m eval.evaluate --offline   # metrics without an LLM
    python -m eval.evaluate --limit 3   # metrics with real models (about 3 requests per question)
    python -m eval.experiment    # prompt, dataset and an experiment in LangSmith

## Sample outputs
`output/<user_id>/query_1.json` to `query_8.json` hold the results of the eight test queries for two
users. Each file lists the chart PNGs it created.

The free OpenRouter models were slow and often unavailable during the run, so the set is mixed:

| Queries | Produced by |
|---|---|
| usr_a1b2c3d4: 1, 2, 3, 6 and usr_i9j0k1l2: 1, 3 | the model `recursive/flint-v1.1:free` |
| usr_a1b2c3d4: 4, 5 and usr_i9j0k1l2: 2, 4, 5, 6 | `MOCK_LLM=1` (rule planner, no model) |
| queries 7 and 8 for both users | input guardrails, which block before any model call |

## Architecture
A single ReAct (Reason + Act) agent, orchestrated as a LangGraph state graph. LangChain's `ChatOpenAI`
talks to OpenRouter.

```mermaid
graph TD;
  __start__([__start__]):::first
  load_user(load_user)
  input_guard(input_guard)
  load_profile(load_profile)
  check_coverage(check_coverage)
  agent(agent)
  run_tools(run_tools)
  rules(rules)
  write_answer(write_answer)
  no_data_answer(no_data_answer)
  output_guard(output_guard)
  remember(remember)
  __end__([__end__]):::last
  __start__ --> load_user;
  agent -. answer .-> output_guard;
  agent -.-> rules;
  agent -. tools .-> run_tools;
  check_coverage -. stop .-> __end__;
  check_coverage -. go .-> agent;
  input_guard -. stop .-> __end__;
  input_guard -. go .-> load_profile;
  load_profile --> check_coverage;
  load_user -. stop .-> __end__;
  load_user -. go .-> input_guard;
  no_data_answer --> remember;
  output_guard --> remember;
  rules --> write_answer;
  run_tools -. observe .-> agent;
  run_tools -. no_data .-> no_data_answer;
  run_tools -.-> rules;
  write_answer -. no_data .-> no_data_answer;
  write_answer -. check .-> output_guard;
  remember --> __end__;
  agent -. retry .-> agent;
```

Conditional edges:

| From | Goes to |
|---|---|
| load_user, input_guard, check_coverage | END when the request is invalid, blocked or unanswerable |
| agent | run_tools, output_guard (final answer), agent again (broken call, once), rules |
| run_tools | agent (observe), no_data_answer, agent again or rules |
| rules | write_answer (used in mock mode and when the LLM fails) |
| write_answer | output_guard, or no_data_answer |

The loop allows 3 rounds of tool use. The prompt asks the model to reason step by step before
acting and to check its numbers before answering. Its reasoning is not shown to the user.

| File | Job |
|---|---|
| app/pipeline.py | Public interface: runs the graph and builds the output |
| app/graph.py | LangGraph state, nodes and edges, prompts |
| app/tracing.py | LangSmith tracing with redaction |
| eval/golden.py, metrics.py, evaluate.py, experiment.py | Golden questions, metrics and the evaluation run |
| app/tools.py | The five tools and their input validation |
| app/charts.py | Chart drawing |
| app/guardrails.py | Input, output and redaction rules |
| app/llm.py | OpenRouter, retry, fallback, circuit breaker, token budget |
| app/planner.py | Rule-based replacement for the LLM (mock and fallback) |
| streamlit_app.py, app/ui_charts.py | Demo screen with interactive charts (extra, not in the brief) |
| app/cache.py, data.py, audit.py, config.py | Cache, data preparation, log, settings |

## Key design decisions
- **The LLM never calculates and never runs code.** It chooses from fixed tools; pandas calculates.
- **Isolation by construction.** `UserTools` holds only one user's rows. `user_id` is not in the
  tool schemas, and one sent by the model is ignored.
- **The user's name is not sent to the LLM.** Merchant names can be, for drill-down answers;
  names and merchants are removed from logs and never used in chart file names.
- **Grounding.** Every amount, percentage and month in the answer must match a computed result,
  otherwise the answer is replaced by a sentence built from the results.
- **Cache.** In-memory, 1 hour expiry. A hash of the user's rows invalidates it when data changes.
- **Dates.** "Today" is the latest date in the data. "Last 3 months" includes the current month.
- **Any period.** Beyond the four periods in the brief, every tool also accepts `last_N_months`,
  one month (`2025-03`) or a range (`2025-07_to_2025-09`). The pattern is validated.
- **Income** is every negative amount, including refunds and cashback, as the brief defines it.
- **LangGraph for orchestration.** Branches, the single retry and the fallback are visible as
  edges. The graph state holds no DataFrame, so raw transactions are not copied into traces.
- **Own retry, fallback and breaker** around `ChatOpenAI`, so each behaviour is tested here.
- **No vector database or MCP.** The data is one small table and filtering it is exact.

## Tracing (LangSmith)
Set `TRACE_TO_LANGSMITH=1` and `LANGSMITH_API_KEY` in `.env`, plus `LANGSMITH_ENDPOINT` for your
account's region (see `.env.example`). `python -m eval.upload_to_langsmith` uploads the prompt
and the golden questions. Each request is one trace showing
every node, its latency and the LLM token counts. Names and merchants are replaced by
`[REDACTED]` before anything is sent (tested in `tests/test_graph.py`). Amounts, categories and
user IDs are still sent, so tracing is off by default. LangChain's automatic tracing is switched
off because it would skip redaction.

## Evaluation
The "retrieved context" is what the tools computed, not text chunks.

| Metric | Meaning | How |
|---|---|---|
| Context precision | Tools called that were needed | code, against golden set |
| Context recall | Needed facts present in the tool results | code, against golden set |
| Groundedness | Numbers in the model's text that exist in the results | code, before the guardrail |
| Faithfulness | Sentences supported by the results | LLM judge (fallback model) |
| Answer relevancy | Answer addresses the question | LLM judge (fallback model) |

Also reported: safety pass rate, latency, tokens and cost (`PRICE_INPUT_PER_M`,
`PRICE_OUTPUT_PER_M`; zero for free models). With tracing on, scores are attached to each trace.

The offline run scores 1.0 on the code-based metrics. That checks the tools and the rule planner,
not a model: the golden questions were written for this data and the set is small. Only a
real-model run says something about answer quality.

## Limitations
- Pattern-based guardrails can miss reworded attacks and can block some valid questions.
  Isolation does not depend on them.
- The grounding check verifies that a number exists in the results, not that the sentence uses
  it correctly. Numbers written as words are not checked.
- Named months without a year are read as the current data year.
- Periods are whole months. Days and weeks ("last 10 days") are not supported; the assistant says so.
- Cache, history and circuit breaker live in one process and are not thread-safe.
- The token count is an estimate (4 characters per token).
- The timeout is per attempt, so retries plus the fallback model can take longer overall.
- One data observation: one user has extra rent payments in some months. They are treated as
  genuine.

## With more time
A small classifier for injection and scope, structured claims for stronger grounding, an overall
request deadline, Redis for a shared cache, and a larger evaluation set built from real questions.

## Product measurement note
**Question:** does asking about your money make Vola users come back?

- **Primary metric:** share of users still active in week 4 after first seeing the feature.
- **Guardrail metrics:** answers reported as wrong (thumbs down), cash advance repayment rate
  (the feature must not hurt it), p95 latency, fallback rate and cost per user.
- **Assignment:** by hash of `user_id`, 50/50, so a user always sees the same version. Check that
  both groups have similar past activity and advance use.
- **Analysis:** compare everyone assigned, not only people who used the feature.
- **Duration:** assuming 30% baseline retention and a 3 point lift worth detecting (80% power,
  5% significance), about 3,800 users per group. Enrol for 2 weeks and follow each user for
  4 weeks: about 6 weeks. The baseline is an assumption; replace it with Vola's real figure.
