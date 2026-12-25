"""Demo screen. It only shows things; calculations and safety checks stay in app/.

Run:  streamlit run streamlit_app.py
"""
from pathlib import Path

import streamlit as st  # turns this script into a web page

from app.config import Settings
from app.data import load_transactions
from app.pipeline import TransactionRAGPipeline
from app.tools import UserTools
from app.ui_charts import figure_for

SAMPLE_FILE = Path("data/assessment_transaction_data.xlsx")
DEMO_OUTPUT = "output/demo"  # keeps demo PNGs apart from the submission outputs
EXAMPLES = ["Am I saving money?", "What did I spend the most on last month?",
            "Show me my spending trend", "Show me my food spending",
            "Give me a full financial report", "How much did I spend on travel in March 2025?"]
PERIODS = {"Last month": ("last_month", 1), "Last 3 months": ("last_3_months", 3),
           "Last 6 months": ("last_6_months", 6), "All data": ("all", 24)}

st.set_page_config(page_title="Transaction assistant", page_icon="💳", layout="wide")


def money(text: str) -> str:
    return text.replace("$", r"\$")  # a bare "$" would start a maths formula


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    uploaded = st.file_uploader("Upload another transactions file (optional)", type="xlsx")
    offline = st.toggle("Offline mode (no LLM)", help="Uses built-in rules instead of the model. "
                        "Good for practice: it uses no free requests.")

source = uploaded or (SAMPLE_FILE if SAMPLE_FILE.exists() else None)
if source is None:
    st.info("Upload the Excel file in the sidebar to start.")
    st.stop()

# Streamlit re-runs this script on every click, so the pipeline (and its cache) is kept
# in session_state. A new file or mode creates a new one.
key = (getattr(uploaded, "file_id", "sample"), offline)
if st.session_state.get("key") != key:
    settings = Settings(output_dir=DEMO_OUTPUT)
    settings.mock = offline or settings.mock
    try:
        st.session_state.pipeline = TransactionRAGPipeline(load_transactions(source), settings)
    except Exception:
        st.error("This file can't be read. It needs a 'Transactions' sheet with the six columns.")
        st.stop()
    st.session_state.key = key
    st.session_state.chats = {}  # one chat per user, never mixed

pipeline = st.session_state.pipeline
names = pipeline.df.drop_duplicates("user_id").set_index("user_id")["user_name"].to_dict()

with st.sidebar:
    # In a real product the user_id comes from login. The dropdown stands in for that.
    user_id = st.selectbox("Signed-in user", list(names), format_func=names.get)
    page = st.radio("Page", ["Overview", "Ask a question"])
    if st.button("Clear chat"):
        st.session_state.chats[user_id] = []

chat = st.session_state.chats.setdefault(user_id, [])


def draw(result: dict, chart_key: str):
    """Interactive chart plus its explanation."""
    drawn = figure_for(result)
    if drawn:
        figure, explanation = drawn
        st.plotly_chart(figure, key=chart_key)
        st.caption(money(explanation))


# ---------- overview page ----------
def overview():
    st.title(f"{names[user_id]}: money overview")
    label = st.radio("Time period", list(PERIODS), index=2, horizontal=True)
    period, months = PERIODS[label]
    user_df = pipeline.df[pipeline.df["user_id"] == user_id].copy()  # this user's rows only
    user_df.attrs = {"parents": pipeline.parents, "subcategories": pipeline.subcategories}
    tools = UserTools(user_id, user_df, pipeline.today, DEMO_OUTPUT)

    flow = tools.run("plot_income_vs_expense", {"months": months})
    if flow.get("empty"):
        st.info(flow["message"])
        return
    cards = st.columns(4)
    cards[0].metric("Money in", f"${flow['total_income']:,}", help="Salary, freelance, refunds, cashback")
    cards[1].metric("Money out", f"${flow['total_expense']:,}", help="All spending in the period")
    cards[2].metric("Net savings", f"${flow['net']:,}", help="Money in minus money out")
    cards[3].metric("Savings rate", f"{flow['savings_rate_pct']}%", help="Share of money in that you kept")
    st.markdown(f"Figures cover **{flow['period']}**. Hover over any chart to see exact amounts, "
                "and click a legend item to hide or show it.")

    left, right = st.columns(2)
    with left:
        draw(tools.run("plot_category_breakdown", {"period": period}), "o_breakdown")
    with right:
        draw(flow, "o_flow")
    with left:
        draw(tools.run("plot_monthly_spending_trend", {"months": max(months, 3)}), "o_trend")
    with right:
        category = st.selectbox("Look inside a category", sorted(user_df["parent"].unique()),
                                format_func=str.title,
                                index=sorted(user_df["parent"].unique()).index("HOUSING")
                                if "HOUSING" in set(user_df["parent"]) else 0)
        if category == "INCOME":
            st.info("Income is shown in the income chart. Pick a spending category.")
        else:
            detail = tools.run("plot_top_subcategories", {"parent_category": category, "period": period})
            if detail.get("empty"):
                st.info(money(detail["message"]))
            else:
                draw(detail, "o_detail")


# ---------- question page ----------
def show(question: str, result: dict, number: int):
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        flags = result["guardrail_flags"]
        if set(flags) & {"prompt_injection", "cross_user_request", "off_topic"}:
            st.warning(money(result["response"]))
        elif set(flags) & {"no_data", "cannot_predict", "unsupported_period"}:
            st.info(money(result["response"]))
        else:
            st.markdown(money(result["response"]))
        if "llm_fallback" in flags:
            st.caption("The model was unavailable, so this answer was built from your data by rules.")

        for i, operation in enumerate(result["data_summary"].get("operations", [])):
            draw(operation, f"c{number}_{i}")
        for i, path in enumerate(result["visualizations"]):
            if Path(path).exists():
                st.download_button(f"Download chart {i + 1} (PNG)", Path(path).read_bytes(),
                                   file_name=Path(path).name, key=f"d{number}_{i}")
        with st.expander("How this was answered"):
            tools_used = [o["tool"] for o in result["data_summary"].get("operations", [])]
            st.write({"tools": tools_used, "safety flags": flags or "none",
                      "profile from cache": result["cache_hit"],
                      "time in ms": result["latency_ms"]})
            st.json(result, expanded=False)


def ask():
    st.title("Ask about your transactions")
    st.markdown("Ask in plain English. Answers use only your own data, and the assistant tells "
                "you when it can't answer.")
    columns = st.columns(3)
    clicked = None
    for i, example in enumerate(EXAMPLES):
        if columns[i % 3].button(example, width="stretch"):
            clicked = example
    for number, (question, result) in enumerate(chat):
        show(question, result, number)
    question = st.chat_input("Type your question") or clicked
    if question:
        with st.spinner("Working on it..."):
            result = pipeline.run(user_id=user_id, prompt=question)
        chat.append((question, result))
        show(question, result, len(chat) - 1)


if page == "Overview":
    overview()
else:
    ask()
