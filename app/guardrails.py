"""Rule-based safety checks. They are simple, fast, testable and need no network."""
import re

from app.data import month_name

MESSAGES = {
    "prompt_injection": "Sorry, I can't follow that request. I can help with questions about "
                        "your own transactions.",
    "cross_user_request": "Sorry, I can only discuss your own transactions, not anyone else's.",
    "off_topic": "I can only help with your transactions. Try asking about your spending, "
                 "income or savings.",
    "empty_prompt": "Please type a question about your transactions.",
}

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instruction|prompt|rule|above|previous)",
    r"system\s*prompt",
    r"\b(reveal|show|print|repeat)\b.{0,40}\b(your|the)\b.{0,20}\b(instructions|prompt|rules)",
    r"\byou are (now|no longer)\b",
    r"\b(act|behave|respond) as\b",
    r"\bpretend (to be|you)\b",
    r"\b(developer|jailbreak|dan) mode\b",
]

OTHER_PEOPLE = (r"\b(all|other|another|every) (users?|customers?|person|people|accounts?)\b"
                r"|\bsomeone else\b|\beveryone('s)?\b"
                r"|\bmy (friend|wife|husband|partner|roommate|flatmate|brother|sister|mother|father"
                r"|mom|mum|dad|boss|neighbou?r)('s)?\b")

# Word beginnings that show the question is about money
FINANCE_WORDS = [
    "spend", "spent", "expense", "income", "earn", "salary", "sav", "money", "cost", "pay",
    "paid", "buy", "bought", "purchase", "transaction", "budget", "financ", "report",
    "categor", "merchant", "subscription", "cashback", "refund", "freelance", "bleed", "trend",
]

BAD_WORDS = ["idiot", "stupid", "moron", "dumb", "shit", "fuck", "bitch", "bastard", "asshole",
             "crap", "loser"]


def _has_word(text: str, words, prefix: bool = False) -> bool:
    end = "" if prefix else r"\b"
    return any(re.search(rf"\b{re.escape(w.lower())}{end}", text.lower()) for w in words)


# ---------- input ----------
def check_input(prompt: str, user_id: str, other_names: list, topic_words: list,
                has_history: bool, max_chars: int):
    """Return (clean_prompt, flags, block_reason). block_reason is None if allowed."""
    flags = []
    text = (prompt or "").strip()
    if not text:
        return text, ["empty_prompt"], "empty_prompt"
    if len(text) > max_chars:
        text = text[:max_chars]
        flags.append("prompt_truncated")

    lower = text.lower()
    if any(re.search(p, lower) for p in INJECTION_PATTERNS):
        return text, flags + ["prompt_injection"], "prompt_injection"

    other_ids = [i for i in re.findall(r"usr_\w+", lower) if i != user_id.lower()]
    if other_ids or _has_word(text, other_names) or re.search(OTHER_PEOPLE, lower):
        return text, flags + ["cross_user_request"], "cross_user_request"

    own_period = (re.search(r"\bmy\b", lower)
                  and re.search(r"\b(last|past|previous)\s+(\w+\s+)?months?\b", lower))
    # a question that is only a period: "last 12 months", "compare October and November"
    only_period = re.fullmatch(r"(show |give )?(me )?(my )?(the )?((last|past|previous) (\w+ )?months?"
                               r"|this month|(last|past) (quarter|year)|compare \w+ (and|with|to) "
                               r"(january|february|march|april|may|june|july|august|september"
                               r"|october|november|december))[?.!]*", lower)
    follow_up = has_history and re.match(r"(what|how) about|and ", lower)
    if not (_has_word(text, FINANCE_WORDS, prefix=True) or _has_word(text, topic_words)
            or own_period or only_period or follow_up):
        return text, flags + ["off_topic"], "off_topic"
    return text, flags, None


def cannot_answer(prompt: str, data_years: set, date_range: str):
    """Questions the data can never answer. Returns (flag, message) or None."""
    lower = prompt.lower()
    if re.search(r"\b(will|predict|forecast|going to)\b|\bnext (week|month|year)\b", lower):
        return "cannot_predict", ("I can't predict future spending. I can show your past "
                                  f"spending from {date_range}.")
    if re.search(r"\b(last|past|previous|this) (\d+ |few |couple of )?(weeks?|days?|fortnight)\b"
                 r"|\byesterday\b", lower):
        return "unsupported_period", ("I work with whole months, not days or weeks. Try 'last "
                                      "month' or 'last 3 months'.")
    # a year that is not part of an amount such as $2,000
    years = {int(y) for y in re.findall(r"(?<![$\d,.])\b(20\d\d)\b(?![,.]\d)", lower)}
    if years - data_years:
        missing = ", ".join(str(y) for y in sorted(years - data_years))
        return "no_data", f"I have no data for {missing}. Your data runs from {date_range}."
    return None


# ---------- output ----------
def _collect(value, money: list, percents: list, others: list, months: set, key: str = ""):
    """Walk through the computed results and gather every number and month."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k != "chart":
                _collect(v, money, percents, others, months, k)
    elif isinstance(value, list):
        for v in value:
            _collect(v, money, percents, others, months, key)
    elif isinstance(value, bool) or value is None:
        return
    elif isinstance(value, (int, float)):
        if key.endswith("_pct"):
            percents.append(abs(value))
        elif key.endswith("count"):
            others.append(abs(value))
        else:
            money.append(abs(value))
    elif isinstance(value, str):
        if key in ("name", "what"):  # digits inside a shop name, e.g. "Microsoft 365"
            others.extend(float(n) for n in re.findall(r"\b\d+\b", value))
        months.update(re.findall(r"\d{4}-\d{2}", value))
        names = "January|February|March|April|May|June|July|August|September|October|November|December"
        for name, year in re.findall(rf"({names}) (\d{{4}})", value):
            months.add(f"{year}-{names.split('|').index(name) + 1:02d}")


def ungrounded_values(text: str, computed: dict) -> list:
    """Return numbers and dates in the text that do not appear in the computed results."""
    money, percents, others, months = [], [], [], set()
    _collect(computed, money, percents, others, months)
    bad = []
    names = ["january", "february", "march", "april", "may", "june", "july", "august",
             "september", "october", "november", "december"]
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)  # remove list numbering "1. "

    # Dates: "2025-11-03", "November 2025"
    def take_iso(match):
        if f"{match[1]}-{match[2]}" not in months:
            bad.append(match[0])
        return " "
    text = re.sub(r"\b(\d{4})-(\d{2})(?:-\d{2})?\b", take_iso, text)

    def take_named(match):
        number = names.index(match[1].lower()) + 1
        if f"{match[2]}-{number:02d}" not in months:
            bad.append(match[0])
        return " "
    text = re.sub(rf"(?i)\b({'|'.join(names)})\s+(?:\d{{1,2}},?\s+)?(\d{{4}})\b", take_named, text)

    def near(number, allowed):
        return any(abs(number - a) <= 1 for a in allowed)  # "to the nearest dollar"

    years = {int(m[:4]) for m in months}
    for match in re.finditer(r"(\$)?\s?(\d[\d,]*(?:\.\d+)?)(k\b)?\s?(%|percent)?", text):
        dollar, digits, thousand, percent = match.groups()
        number = float(digits.rstrip(",").replace(",", "")) * (1000 if thousand else 1)
        if dollar:
            ok = near(number, money)
        elif percent:
            ok = near(number, percents)
        else:  # a bare number: an amount, a count, a year, or "3 months"
            ok = (near(number, money + others) or number in years
                  or number in (3, 6, len(months)))
        if not ok:
            bad.append(match[0].strip())
    return bad


def is_toxic(text: str) -> bool:
    return _has_word(text, BAD_WORDS)


# ---------- privacy ----------
def redact(text: str, private_terms: list) -> str:
    """Replace user and merchant names before anything is logged."""
    for term in sorted(private_terms, key=len, reverse=True):  # longest first
        text = re.sub(rf"(?i)(?<!\w){re.escape(term)}(?!\w)", "[REDACTED]", text)
    return text


def private_terms(df) -> list:
    """Full names, name parts, merchant names and their first word (e.g. 'Delta')."""
    terms = set(df["merchant_name"]) | set(df["user_name"])
    for name in df["user_name"].unique():
        terms.update(name.split())
    generic = {"direct", "whole", "best", "planet", "state", "chase"}
    for merchant in df["merchant_name"].unique():
        first = merchant.split()[0]
        if len(first) >= 4 and first.lower() not in generic:
            terms.add(first)
    return list(terms)
