"""The four chart drawings. They only draw; the numbers are computed in tools.py."""
import os

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")  # keeps legends inside
    plt.close(fig)  # free memory
    return path


def trend_chart(months, totals, rolling, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(months, totals, marker="o", label="Monthly spend")
    ax.plot(months, rolling, linestyle="--", label="3-month rolling average")
    ax.set_title(title)
    ax.set_ylabel("US dollars")
    ax.set_ylim(bottom=0)
    ax.legend()
    return _save(fig, path)


def donut_chart(labels, values, total, title, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, _ = ax.pie(values, startangle=90, wedgeprops={"width": 0.4})
    ax.text(0, 0, f"${total:,}\ntotal", ha="center", va="center", fontsize=14)
    ax.legend(wedges, [f"{name}  ${v:,}" for name, v in zip(labels, values)],
              loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title(title)
    return _save(fig, path)


def income_expense_chart(months, income, expense, net, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(months))
    ax.bar([i - 0.2 for i in x], income, width=0.4, color="green", label="Income")
    ax.bar([i + 0.2 for i in x], expense, width=0.4, color="red", label="Expense")
    if net is not None:
        ax.plot(list(x), net, color="black", marker="o", label="Net savings")
        ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticks(list(x), months)
    ax.set_title(title)
    ax.set_ylabel("US dollars")
    ax.set_ylim(top=max(income + expense) * 1.3)  # room for the legend
    ax.legend(loc="upper center", ncol=3)
    return _save(fig, path)


def bar_chart(labels, values, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(labels[::-1], values[::-1])  # reversed so the biggest is on top
    ax.set_title(title)
    ax.set_xlabel("US dollars")
    return _save(fig, path)
