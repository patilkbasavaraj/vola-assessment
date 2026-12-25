"""TransactionRAGPipeline: the public interface. The steps themselves are in graph.py."""
import time
import uuid

from app import guardrails, planner
from app.audit import AuditLog
from app.cache import UserCache, fingerprint
from app.config import Settings
from app.data import month_name, prepare
from app.graph import build_graph
from app.llm import OpenRouterLLM
from app.tools import UserTools
from app.tracing import build_tracer

# (x axis, y axis) of each chart, remembered so later charts stay consistent
CHART_AXES = {
    "plot_monthly_spending_trend": ("month", "spending in USD"),
    "plot_category_breakdown": ("category (donut segment)", "spending in USD"),
    "plot_income_vs_expense": ("month", "income, expense and net in USD"),
    "plot_top_subcategories": ("spending in USD", "subcategory"),
}


class TransactionRAGPipeline:
    def __init__(self, df, settings: Settings = None, llm=None):
        self.settings = settings or Settings()
        self.df = prepare(df)
        self.today = self.df["transaction_date"].max()  # the dataset's "today"
        self.parents = sorted(self.df["parent"].unique())
        self.subcategories = sorted(self.df["subcategory"].unique())
        self.cache = UserCache(self.settings.cache_ttl_seconds, self.settings.history_size)
        self.llm = llm or OpenRouterLLM(self.settings)
        self.private_terms = guardrails.private_terms(self.df)
        self.audit = AuditLog(self.settings.log_file, self.private_terms)
        self.tracer, self.tracing_client = build_tracer(self.settings, self.private_terms)
        self.graph = build_graph(self)
        self.last_run = {}  # details of the latest request, used by the evaluation

    # ---------- public method ----------
    def run(self, user_id: str, prompt: str) -> dict:
        start, run_id = time.time(), uuid.uuid4()
        result = {"user_name": None, "response": "", "data_summary": {}, "visualizations": [],
                  "cache_hit": False, "latency_ms": 0, "guardrail_flags": []}
        state = {}
        try:
            config = {"run_id": run_id, "run_name": "transaction_pipeline",
                      "callbacks": [self.tracer] if self.tracer else []}
            state = self.graph.invoke(
                {"user_id": user_id, "prompt": prompt, "flags": [],
                 "budget": {"left": self.settings.token_budget}}, config)
            self._fill(result, user_id, state)
        except Exception as error:  # the user never sees a stack trace
            result["response"] = "Sorry, something went wrong. Please try again."
            result["guardrail_flags"].append("internal_error")
            result["error"] = {"code": "internal_error", "type": type(error).__name__}
        result["latency_ms"] = int((time.time() - start) * 1000)
        self.last_run = {"run_id": run_id, "state": state}
        self.audit.write(user_id, prompt, result["response"], result["latency_ms"],
                         result["guardrail_flags"])
        return result

    def _fill(self, result: dict, user_id: str, state: dict) -> None:
        """Turn the final graph state into the output structure."""
        result["response"] = state.get("response", "")
        result["guardrail_flags"] = state.get("flags", [])
        result["cache_hit"] = state.get("cache_hit", False)
        if "invalid_user_id" in result["guardrail_flags"]:
            result["error"] = {"code": "invalid_user_id", "message": "Unknown user_id"}
            return
        result["user_name"] = self.user_rows(user_id)["user_name"].iloc[0]
        results = state.get("results")
        if results is not None:
            result["data_summary"] = {"operations": results}
            result["visualizations"] = [r["chart"] for r in results if "chart" in r]

    # ---------- helpers used by the graph nodes ----------
    def user_rows(self, user_id: str):
        """Only this user's rows. A copy, so nothing can change the shared data."""
        return self.df[self.df["user_id"] == user_id].copy()

    def user_tools(self, user_id: str) -> UserTools:
        rows = self.user_rows(user_id)
        rows.attrs = {"parents": self.parents, "subcategories": self.subcategories}
        return UserTools(user_id, rows, self.today, self.settings.output_dir)

    def other_names(self, user_id: str) -> list:
        own = self.user_rows(user_id)["user_name"].iloc[0]
        return [t for n in self.df["user_name"].unique() if n != own for t in [n, *n.split()]]

    def topic_words(self, user_id: str) -> list:
        merchants = list(self.user_rows(user_id)["merchant_name"].unique())
        short = [m.split()[0] for m in merchants if len(m.split()[0]) >= 4
                 and m.split()[0].lower() not in planner.GENERIC_WORDS]  # "Delta"
        return (merchants + short + self.parents + self.subcategories
                + ["groceries", "rent", "gym", "balance", "broke"])

    def profile(self, user_id: str):
        """Return (profile, cache_hit). Recomputed when expired or the data changed."""
        user_df = self.user_rows(user_id)
        key, mark = f"user:{user_id}:profile", fingerprint(user_df)
        cached = self.cache.get(key)
        if cached and cached["fingerprint"] == mark:
            return cached["profile"], True
        if cached:
            self.cache.invalidate(user_id)  # data changed: history is stale too
        spend = user_df[user_df["transaction_amount"] > 0]
        totals = spend.groupby("parent")["transaction_amount"].sum().nlargest(3)
        monthly = spend.groupby("month")["transaction_amount"].sum()
        profile = {
            "name": user_df["user_name"].iloc[0],
            "date_range": f"{month_name(user_df['month'].min())} to {month_name(user_df['month'].max())}",
            "top_categories": [{"name": k, "amount": int(v)} for k, v in totals.items()],
            "average_monthly_spend": int(round(monthly.mean())) if len(monthly) else 0,
        }
        self.cache.set(key, {"profile": profile, "fingerprint": mark})
        return profile, False

    def remember(self, user_id, prompt, text, results):
        self.cache.add_history(user_id, {"prompt": prompt,
                                         "operation": [r["tool"] for r in results],
                                         "result_summary": text[:150]})
        charts = [r for r in results if "chart" in r]
        if charts:
            last = charts[-1]
            x_axis, y_axis = CHART_AXES[last["tool"]]
            self.cache.set(f"user:{user_id}:viz_state",
                           {"chart": last["tool"], "x_axis": x_axis, "y_axis": y_axis,
                            "period": last["period"], "filter": last.get("what")})
