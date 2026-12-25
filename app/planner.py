"""Rules that replace the LLM: used for MOCK_LLM=1 and when the real LLM is unavailable."""
import re

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]

# everyday words -> parent category
CATEGORY_WORDS = {
    "FOOD": ["food", "grocer", "coffee", "restaurant", "dining"],
    "HOUSING": ["housing", "rent", "utilit", "internet"],
    "TRAVEL": ["travel", "flight", "hotel"],
    "HEALTH": ["health", "gym", "doctor", "pharmacy"],
    "SHOPPING": ["shopping", "clothes", "clothing", "electronics"],
    "TRANSPORT": ["transport", "fuel", "rideshare"],
    "ENTERTAINMENT": ["entertainment", "streaming", "movie"],
    "FINANCE": ["insurance", "finance"],
    "EDUCATION": ["education", "course"],
    "PETS": ["pet"],
}


def find_category(text: str):
    for parent, words in CATEGORY_WORDS.items():
        if any(re.search(rf"\b{w}", text) for w in words):
            # "financial report" is not the FINANCE category
            if parent == "FINANCE" and re.search(r"\bfinancial", text):
                continue
            return parent
    return None


def find_month(text: str, default_year: int):
    for number, name in enumerate(MONTHS, start=1):
        match = re.search(rf"\b{name}\b(\s+\d{{4}})?", text)
        if not match:
            continue
        # "may" is also a normal word: require "in may" or "may 2025"
        if name == "may" and not (match[1] or re.search(r"\b(in|for|during) may\b", text)):
            continue
        year = int(match[1]) if match[1] else default_year
        return f"{year}-{number:02d}"
    return None


NUMBER_WORDS = {"one": 1, "two": 2, "couple of": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def find_range(text: str, default_year: int):
    """'from July to September' or 'between May and August' -> '2025-07_to_2025-09'."""
    name = rf"({'|'.join(MONTHS)})(?:\s+(\d{{4}}))?"
    match = re.search(rf"\b{name}\s*(?:to|and|until|till|-)\s*{name}\b", text)
    if not match:
        return None
    end_year = int(match[4] or default_year)
    start_year = int(match[2] or end_year)
    return (f"{start_year}-{MONTHS.index(match[1]) + 1:02d}_to_"
            f"{end_year}-{MONTHS.index(match[3]) + 1:02d}")


def find_period(text: str):
    """The period the user asked for, or None if they did not say."""
    words = "|".join(NUMBER_WORDS)
    match = re.search(rf"\b(?:last|past|previous|recent)\s+(\d{{1,2}}|{words})\s+months?\b", text)
    if match:
        count = NUMBER_WORDS.get(match[1]) or int(match[1])
        return f"last_{max(count, 1)}_months"
    if re.search(r"\b(last|previous) month\b", text):
        return "last_month"
    if re.search(r"\bthis month\b", text):
        return "last_1_months"
    if re.search(r"\b(last|past) quarter\b", text):
        return "last_3_months"
    if re.search(r"\b(last|past) year\b", text):
        return "last_12_months"
    if re.search(r"all time|overall|whole year|this year", text):
        return "all"
    return None


def plan(prompt: str, current_year: int) -> list:
    """Return a list of (tool_name, arguments)."""
    text = prompt.lower()
    category = find_category(text)
    span = find_range(text, current_year)
    month = None if span else find_month(text, current_year)
    asked = span or find_period(text)
    period = asked or "last_3_months"
    chosen = {"period": asked} if asked else {}  # trend and income default to 6 months

    if month:
        return [("query_transactions", {"operation": "total", "month": month, "category": category})]
    if re.search(r"merchant|who did i pay|which (store|shop)", text):
        return [("query_transactions", {"operation": "by_merchant", "period": period,
                                        "category": category})]
    if re.search(r"(full|complete).*(report|summary|overview)|financial report", text):
        return [("plot_income_vs_expense", chosen),
                ("plot_category_breakdown", {"period": period}),
                ("plot_monthly_spending_trend", chosen),
                ("plot_top_subcategories", {"parent_category": "HOUSING", "period": period})]
    if re.search(r"financially|how am i doing", text):
        return [("plot_income_vs_expense", chosen), ("plot_category_breakdown", {"period": period})]
    if re.search(r"\bsav|income|earn|bleed", text):
        return [("plot_income_vs_expense", chosen)]
    if re.search(r"trend|over time|changed|monthly|month by month", text):
        return [("plot_monthly_spending_trend", {"category_filter": category, **chosen})]
    if category:
        return [("plot_top_subcategories", {"parent_category": category, "period": period})]
    return [("plot_category_breakdown", {"period": period})]


def write_answer(results: list) -> str:
    """Build a plain sentence for each result. Every number comes from the computed data."""
    lines = []
    for r in results:
        if r.get("empty"):
            lines.append(r["message"])
        elif r["tool"] == "plot_income_vs_expense":
            verdict = "Yes, you are saving" if r["net"] > 0 else "No, you are spending more than you earn"
            lines.append(f"{verdict}. From {r['period']} you received ${r['total_income']:,}, "
                         f"spent ${r['total_expense']:,}, a net of ${abs(r['net']):,}.")
        elif r["tool"] == "plot_monthly_spending_trend":
            first, last = r["items"][0], r["items"][-1]
            if len(r["items"]) == 1:
                lines.append(f"Your {r['what']} in {r['period']} was ${first['amount']:,}.")
                continue
            direction = "rose" if r["change_first_to_last"] > 0 else "fell"
            lines.append(f"Your monthly {r['what']} {direction} from ${first['amount']:,} "
                         f"({first['name']}) to ${last['amount']:,} ({last['name']}).")
        else:
            text = f"For {r['period']}, your total {r.get('what', 'spend')} was ${r['total']:,}."
            if r.get("items"):
                top = r["items"][0]
                text += f" The largest item was {top['name']} at ${top['amount']:,}."
            lines.append(text)
    return " ".join(lines)
