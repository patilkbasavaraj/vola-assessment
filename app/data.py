"""Loading the transactions and working out date periods."""
import re

import pandas as pd

REQUIRED_COLUMNS = [
    "user_id", "user_name", "transaction_date",
    "transaction_amount", "transaction_category_detail", "merchant_name",
]
# Any of: last_month, last_2_months ... last_99_months, all, 2025-07, 2025-07_to_2025-09
MONTH = r"\d{4}-(0[1-9]|1[0-2])"
PERIOD_PATTERN = rf"^(last_month|last_[1-9]\d?_months|all|{MONTH}(_to_{MONTH})?)$"


def load_transactions(path: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="Transactions")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Check the columns and split RENT_HOUSING into subcategory=RENT, parent=HOUSING."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()  # never change the caller's DataFrame
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    # rsplit from the right: the parent is the text after the LAST underscore
    parts = df["transaction_category_detail"].str.rsplit("_", n=1)
    df["subcategory"] = parts.str[0]
    df["parent"] = parts.str[-1]
    df["month"] = df["transaction_date"].dt.to_period("M")  # e.g. 2025-11
    return df


def months_back(today: pd.Timestamp, count: int) -> list:
    """The last `count` calendar months, including today's month."""
    end = today.to_period("M")
    return [end - i for i in range(count - 1, -1, -1)]


def period_months(today: pd.Timestamp, period: str, data: pd.DataFrame) -> list:
    """Turn a period into a list of months. 'Today' is the latest date in the dataset."""
    if period == "last_month":
        return [today.to_period("M") - 1]
    first = data["month"].min()
    available = (today.to_period("M") - first).n + 1
    if period == "all":
        return months_back(today, available)
    last_n = re.match(r"last_(\d+)_months$", period)
    if last_n:  # never go back further than the data does
        return months_back(today, min(int(last_n[1]), available))
    start, _, end = period.partition("_to_")  # one month, or a range
    months = list(pd.period_range(start, end or start, freq="M"))
    if not months:
        raise ValueError(f"Period ends before it starts: {period}")
    return months


def month_name(month) -> str:
    return month.strftime("%B %Y")  # "November 2025"


def range_label(months: list) -> str:
    """Used in chart file names: 2025-11 or 2025-10_to_2025-12."""
    return str(months[0]) if len(months) == 1 else f"{months[0]}_to_{months[-1]}"


def range_text(months: list) -> str:
    """Used in sentences: 'November 2025' or 'October 2025 to December 2025'."""
    if len(months) == 1:
        return month_name(months[0])
    return f"{month_name(months[0])} to {month_name(months[-1])}"
