"""Interactive charts and plain-English explanations for the Streamlit screen.

Each function takes a result computed by tools.py and returns (plotly figure, paragraph).
No LLM is used here, so every number comes straight from the data.
The PNG files required by the brief are still made by charts.py.
"""
import pandas as pd
import plotly.graph_objects as go  # interactive charts with hover

GREEN, RED, BLUE, ORANGE = "#2e7d32", "#c62828", "#1565c0", "#ef6c00"


def _month(value: str) -> str:
    return pd.Period(value, "M").strftime("%b %Y")  # "2025-07" -> "Jul 2025"


def _layout(fig, title, x=None, y=None):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, height=420,
                      margin=dict(l=10, r=10, t=60, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0))
    return fig


def trend(r):
    months = [_month(i["name"]) for i in r["items"]]
    amounts = [i["amount"] for i in r["items"]]
    fig = go.Figure()
    fig.add_scatter(x=months, y=amounts, mode="lines+markers", name="Monthly spend",
                    line=dict(color=BLUE, width=3), hovertemplate="%{x}<br>Spent $%{y:,}<extra></extra>")
    fig.add_scatter(x=months, y=[i["rolling_average"] for i in r["items"]], mode="lines",
                    name="3-month average", line=dict(color=ORANGE, dash="dash"),
                    hovertemplate="%{x}<br>3-month average $%{y:,}<extra></extra>")
    fig.update_yaxes(rangemode="tozero", tickprefix="$")
    high, low = max(r["items"], key=lambda i: i["amount"]), min(r["items"], key=lambda i: i["amount"])
    text = (f"The solid line is what you spent each month. The dashed line averages that month "
            f"with the two before it, which smooths out one-off costs. Your highest month was "
            f"{_month(high['name'])} at ${high['amount']:,} and your lowest was "
            f"{_month(low['name'])} at ${low['amount']:,}.")
    return _layout(fig, "How your spending changed", "Month", "Amount spent (US dollars)"), text


def breakdown(r):
    items = r["items"]
    fig = go.Figure(go.Pie(labels=[i["name"].title() for i in items],
                           values=[i["amount"] for i in items], hole=0.6, sort=False,
                           textinfo="percent", textposition="inside",
                           hovertemplate="%{label}<br>$%{value:,} (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>${r['total']:,}</b><br>total", showarrow=False, font_size=18)
    fig.update_layout(title="Where your money went", height=420,
                      uniformtext_minsize=11, uniformtext_mode="hide",  # hide cramped labels
                      margin=dict(l=10, r=10, t=60, b=10))
    top = items[0]
    text = (f"Each slice is one category's share of your ${r['total']:,} spending for "
            f"{r['period']}. {top['name'].title()} is the largest at ${top['amount']:,}, "
            f"or {top['share_pct']}% of the total.")
    if len(items) > 1:
        text += f" {items[1]['name'].title()} comes next at ${items[1]['amount']:,}."
    return fig, text


def income_expense(r):
    months = [_month(i["name"]) for i in r["items"]]
    fig = go.Figure()
    for key, label, color in [("income", "Income", GREEN), ("expense", "Expense", RED)]:
        fig.add_bar(x=months, y=[i[key] for i in r["items"]], name=label, marker_color=color,
                    hovertemplate=f"%{{x}}<br>{label} $%{{y:,}}<extra></extra>")
    fig.add_scatter(x=months, y=[i["net"] for i in r["items"]], name="Net savings",
                    mode="lines+markers", line=dict(color="black"),
                    hovertemplate="%{x}<br>Net $%{y:,}<extra></extra>")
    fig.update_yaxes(tickprefix="$")
    over = [_month(i["name"]) for i in r["items"] if i["net"] < 0]
    result = f"saved ${r['net']:,}" if r["net"] >= 0 else f"overspent by ${-r['net']:,}"
    text = (f"Green bars are money in and red bars are money out. The black line is the "
            f"difference: above zero you saved, below zero you overspent. For {r['period']} you "
            f"received ${r['total_income']:,}, spent ${r['total_expense']:,} and {result}. ")
    text += (f"You spent more than you earned in {', '.join(over)}." if over
             else "You did not overspend in any month shown.")
    return _layout(fig, "Income compared with expense", "Month", "Amount (US dollars)"), text


def bars(r):
    items = r["items"][::-1]  # biggest on top
    names = [i["name"] if "date" not in i else f"{i['name']} ({i['date']})" for i in items]
    fig = go.Figure(go.Bar(x=[i["amount"] for i in items], y=names, orientation="h",
                           marker_color=BLUE, hovertemplate="%{y}<br>$%{x:,}<extra></extra>"))
    fig.update_xaxes(tickprefix="$")
    top = r["items"][0]
    text = (f"Each bar is one item, longest first. For {r['period']}, the total was "
            f"${r['total']:,} and the largest item was {top['name']} at ${top['amount']:,}.")
    title = f"{r['what'].capitalize()}, {r['period']}"
    return _layout(fig, title, "Amount (US dollars)", "Item"), text


def monthly_totals(r):
    fig = go.Figure(go.Bar(x=[_month(i["name"]) for i in r["items"]],
                           y=[i["amount"] for i in r["items"]], marker_color=BLUE,
                           hovertemplate="%{x}<br>$%{y:,}<extra></extra>"))
    fig.update_yaxes(tickprefix="$")
    text = f"Each bar is one month. The total for {r['period']} was ${r['total']:,}."
    return _layout(fig, f"{r['what'].capitalize()} by month", "Month", "Amount (US dollars)"), text


def figure_for(result: dict):
    """Pick the chart for a tool result. Returns None when there is nothing to draw."""
    if result.get("empty") or not result.get("items"):
        return None
    tool = result["tool"]
    if tool == "plot_monthly_spending_trend":
        return trend(result)
    if tool == "plot_category_breakdown":
        return breakdown(result)
    if tool == "plot_income_vs_expense":
        return income_expense(result)
    if "rolling_average" not in result["items"][0] and result["items"][0]["name"][:4].isdigit():
        return monthly_totals(result)
    return bars(result)
