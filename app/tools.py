"""The fixed set of operations the LLM is allowed to call.

A UserTools object only ever holds ONE user's rows, so no tool can reach another user.
Inputs are validated with pydantic. No code written by the model is ever run.
"""
from typing import Annotated, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app import charts
from app.data import (PERIOD_PATTERN, month_name, months_back, period_months, range_label,
                      range_text)

Period = Annotated[str, Field(pattern=PERIOD_PATTERN, description=(
    "last_month, last_N_months for any number N (e.g. last_2_months), all, one month "
    "YYYY-MM, or a range YYYY-MM_to_YYYY-MM"))]


# ---------- input models (one per tool) ----------
# extra="ignore": if the model sends user_id or anything unknown, it is dropped.
class ToolInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    @field_validator("category", "category_filter", "parent_category", "subcategory",
                     mode="before", check_fields=False)
    @classmethod
    def upper(cls, value):
        return value.upper() if isinstance(value, str) and value else None


class QueryInput(ToolInput):
    operation: Literal["total", "by_category", "by_subcategory", "by_merchant",
                       "by_month", "top_transactions"]
    flow: Literal["spend", "income"] = "spend"
    period: Period = "last_3_months"
    month: Optional[str] = Field(None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$",
                                 description="One named month as YYYY-MM. Overrides period.")
    category: Optional[str] = Field(None, description="Parent category, e.g. FOOD")
    subcategory: Optional[str] = Field(None, description="e.g. GROCERIES")
    merchant: Optional[str] = Field(None, description="One shop or company, e.g. Netflix")
    top_n: int = Field(5, ge=1, le=20)


class TrendInput(ToolInput):
    months: int = Field(6, ge=1, le=24)
    category_filter: Optional[str] = None
    period: Optional[Period] = None  # overrides months, for a range or one month


class BreakdownInput(ToolInput):
    period: Period = "last_3_months"
    top_n: int = Field(7, ge=1, le=12)


class IncomeExpenseInput(ToolInput):
    months: int = Field(6, ge=1, le=24)
    show_net_line: bool = True
    period: Optional[Period] = None  # overrides months, for a range or one month


class SubcategoryInput(ToolInput):
    parent_category: str
    period: Period = "last_3_months"
    top_n: int = Field(5, ge=1, le=15)


TOOLS = {
    "query_transactions": (QueryInput, "Numbers only, no chart. Use it ONLY for a specific "
                           "named month (such as March 2025) or a detail no chart tool covers."),
    "plot_monthly_spending_trend": (TrendInput, "Line chart. Answers 'How has my spending "
                                    "changed over time?'"),
    "plot_category_breakdown": (BreakdownInput, "Donut chart. Answers 'Where is my money "
                                "going?' or 'What did I spend the most on?', including for last month."),
    "plot_income_vs_expense": (IncomeExpenseInput, "Bar chart. Answers 'Am I saving or "
                               "losing money?'"),
    "plot_top_subcategories": (SubcategoryInput, "Bar chart. Answers 'What exactly am I "
                               "spending on inside one category?'"),
}


def tool_schemas() -> list:
    """The tool list in the format OpenRouter (OpenAI style) expects."""
    return [{"type": "function",
             "function": {"name": name, "description": text,
                          "parameters": model.model_json_schema()}}
            for name, (model, text) in TOOLS.items()]


class UserTools:
    def __init__(self, user_id: str, user_df: pd.DataFrame, today: pd.Timestamp, output_dir: str):
        self.user_id = user_id
        self.df = user_df
        self.today = today
        self.output_dir = output_dir

    def run(self, name: str, arguments: dict) -> dict:
        """Validate the arguments, then run the tool. Raises on unknown tool or bad input."""
        if name not in TOOLS:
            raise ValueError(f"Unknown tool: {name}")
        model, _ = TOOLS[name]
        args = model(**arguments)
        self._check_categories(args)
        result = getattr(self, f"_{name}")(args)
        return {"tool": name, **result}

    # ---------- helpers ----------
    def _check_categories(self, args) -> None:
        parents, subs = set(self.df.attrs["parents"]), set(self.df.attrs["subcategories"])
        for value in (getattr(args, "category", None), getattr(args, "category_filter", None),
                      getattr(args, "parent_category", None)):
            if value and value not in parents:
                raise ValueError(f"Unknown category: {value}")
        sub = getattr(args, "subcategory", None)
        if sub and sub not in subs:
            raise ValueError(f"Unknown subcategory: {sub}")

    def _rows(self, months, flow="spend", category=None, subcategory=None, merchant=None) -> pd.DataFrame:
        """Filter this user's rows. Positive amount = spending, negative = income."""
        df = self.df[self.df["month"].isin(months)]
        df = df[df["transaction_amount"] > 0] if flow == "spend" else df[df["transaction_amount"] < 0]
        if category:
            df = df[df["parent"] == category]
        if subcategory:
            df = df[df["subcategory"] == subcategory]
        if merchant:  # "uber" also matches "Uber Trip"
            df = df[df["merchant_name"].str.lower().str.startswith(merchant.lower())]
        return df.assign(amount=df["transaction_amount"].abs())

    def _months(self, a) -> list:
        """For the two tools that take `months`: an explicit period wins."""
        if a.period:
            return period_months(self.today, a.period, self.df)
        return months_back(self.today, a.months)

    def _empty(self, months, what: str, category=None, subcategory=None, flow="spend", merchant=None) -> dict:
        """Explain why there is no data and suggest a month that has some."""
        all_months = list(self.df["month"].unique())
        found = self._rows(all_months, flow, category, subcategory, merchant)
        message = f"I found no {what} for {range_text(months)}."
        first, last = self.df["month"].min(), self.df["month"].max()
        message += f" Your data runs from {month_name(first)} to {month_name(last)}."
        if not found.empty:
            message += f" The latest month with {what} is {month_name(found['month'].max())}."
        return {"empty": True, "period": range_text(months), "message": message}

    def _path(self, chart: str, months, extra: str = "") -> str:
        # File names use user_id only, never a name or merchant
        name = f"{self.user_id}_{chart}{extra}_{range_label(months)}.png"
        return f"{self.output_dir.rstrip('/')}/{name}"

    @staticmethod
    def _grouped(df: pd.DataFrame, column: str) -> list:
        totals = df.groupby(column)["amount"].sum().sort_values(ascending=False)
        whole = totals.sum()
        return [{"name": str(k), "amount": int(v), "share_pct": round(100 * v / whole)}
                for k, v in totals.items()]

    # ---------- the tools ----------
    def _query_transactions(self, a: QueryInput) -> dict:
        months = [pd.Period(a.month, "M")] if a.month else period_months(self.today, a.period, self.df)
        df = self._rows(months, a.flow, a.category, a.subcategory, a.merchant)
        label = a.merchant or (a.subcategory or a.category or "").lower()
        what = f"{label} {a.flow}".strip()
        if df.empty:
            return self._empty(months, what, a.category, a.subcategory, a.flow, a.merchant)

        result = {"period": range_text(months), "what": what, "total": int(df["amount"].sum()),
                  "count": int(len(df)), "month_count": len(months)}
        columns = {"by_category": "parent", "by_subcategory": "subcategory",
                   "by_merchant": "merchant_name"}
        if a.operation in columns:
            result["items"] = self._grouped(df, columns[a.operation])[:a.top_n]
        elif a.operation == "by_month":
            totals = df.groupby("month")["amount"].sum()
            result["items"] = [{"name": str(m), "amount": int(v)} for m, v in totals.items()]
        elif a.operation == "top_transactions":
            top = df.nlargest(a.top_n, "amount")
            result["items"] = [{"date": str(r.transaction_date.date()), "name": r.merchant_name,
                                "amount": int(r.amount)} for r in top.itertuples()]
        return result

    def _plot_monthly_spending_trend(self, a: TrendInput) -> dict:
        months = self._months(a)
        what = f"{(a.category_filter or '').lower()} spend".strip()
        if self._rows(months, category=a.category_filter).empty:
            return self._empty(months, what, a.category_filter)

        # Compute over ALL history first, so the rolling average can use earlier months
        history = period_months(self.today, "all", self.df)
        monthly = (self._rows(history, category=a.category_filter)
                   .groupby("month")["amount"].sum().reindex(history, fill_value=0))
        rolling = monthly.rolling(3, min_periods=1).mean().round()
        shown = [m for m in months if m in history]
        totals = [int(monthly[m]) for m in shown]
        averages = [int(rolling[m]) for m in shown]
        extra = f"_{a.category_filter.lower()}" if a.category_filter else ""
        path = charts.trend_chart([str(m) for m in shown], totals, averages,
                                  "Monthly spending", self._path("spending_trend", shown, extra))
        return {"period": range_text(shown), "what": what, "chart": path, "month_count": len(shown),
                "items": [{"name": str(m), "amount": t, "rolling_average": r}
                          for m, t, r in zip(shown, totals, averages)],
                "change_first_to_last": totals[-1] - totals[0]}

    def _plot_category_breakdown(self, a: BreakdownInput) -> dict:
        months = period_months(self.today, a.period, self.df)
        df = self._rows(months)
        if df.empty:
            return self._empty(months, "spend")
        items = self._grouped(df, "parent")
        total = int(df["amount"].sum())
        if len(items) > a.top_n:  # group the small ones as Other
            rest = sum(i["amount"] for i in items[a.top_n:])
            items = items[:a.top_n] + [{"name": "OTHER", "amount": rest,
                                        "share_pct": round(100 * rest / total)}]
        path = charts.donut_chart([i["name"] for i in items], [i["amount"] for i in items], total,
                                  f"Spending by category, {range_text(months)}",
                                  self._path("category_breakdown", months))
        return {"period": range_text(months), "month_count": len(months), "total": total,
                "items": items, "chart": path}

    def _plot_income_vs_expense(self, a: IncomeExpenseInput) -> dict:
        history = period_months(self.today, "all", self.df)
        wanted = self._months(a)
        months = [m for m in wanted if m in history]
        if not months:
            return self._empty(wanted, "transactions")
        income = self._rows(months, "income").groupby("month")["amount"].sum()
        expense = self._rows(months, "spend").groupby("month")["amount"].sum()
        if income.empty and expense.empty:
            return self._empty(months, "transactions")
        income = [int(v) for v in income.reindex(months, fill_value=0)]
        expense = [int(v) for v in expense.reindex(months, fill_value=0)]
        net = [i - e for i, e in zip(income, expense)]
        path = charts.income_expense_chart(
            [str(m) for m in months], income, expense, net if a.show_net_line else None,
            "Income vs expense", self._path("income_vs_expense", months))
        total_income, total_net = sum(income), sum(net)
        return {"period": range_text(months), "month_count": len(months), "chart": path,
                "total_income": total_income, "total_expense": sum(expense), "net": total_net,
                "savings_rate_pct": round(100 * total_net / total_income) if total_income else 0,
                "months_overspent_count": sum(1 for n in net if n < 0),
                "items": [{"name": str(m), "income": i, "expense": e, "net": n}
                          for m, i, e, n in zip(months, income, expense, net)]}

    def _plot_top_subcategories(self, a: SubcategoryInput) -> dict:
        months = period_months(self.today, a.period, self.df)
        df = self._rows(months, category=a.parent_category)
        what = f"{a.parent_category.lower()} spend"
        if df.empty:
            return self._empty(months, what, a.parent_category)
        # One subcategory only? Then merchants are more useful than a single bar
        column = "subcategory" if df["subcategory"].nunique() > 1 else "merchant_name"
        items = self._grouped(df, column)[:a.top_n]
        path = charts.bar_chart(
            [i["name"] for i in items], [i["amount"] for i in items],
            f"{a.parent_category.title()} spending, {range_text(months)}",
            self._path("top_subcategories", months, f"_{a.parent_category.lower()}"))
        return {"period": range_text(months), "month_count": len(months), "what": what,
                "total": int(df["amount"].sum()), "items": items, "chart": path}
