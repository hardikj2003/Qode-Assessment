"""Domain constants.

Selectors, URLs and market vocabulary live here so that a change in X's DOM or
in the NSE ticker universe is a one-file edit rather than a grep across the
scraper. Nothing here is user-configurable; anything that is belongs in
``default.yaml``.
"""

from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------- #
# X / Twitter surface
# --------------------------------------------------------------------------- #
X_BASE_URL: Final[str] = "https://x.com"
X_LOGIN_URL: Final[str] = f"{X_BASE_URL}/i/flow/login"
X_HOME_URL: Final[str] = f"{X_BASE_URL}/home"
X_SEARCH_URL: Final[str] = f"{X_BASE_URL}/search"

#: "Latest" tab. Chronological ordering is what makes a 24h window tractable —
#: the "Top" tab reorders by engagement and silently truncates recent content.
SEARCH_TAB_LATEST: Final[str] = "live"

# data-testid attributes are X's most stable hooks: class names are hashed and
# rotate on every deploy, testids survive for months.
TESTID_TWEET: Final[str] = "tweet"
TESTID_TWEET_TEXT: Final[str] = "tweetText"
TESTID_USER_NAME: Final[str] = "User-Name"
TESTID_REPLY: Final[str] = "reply"
TESTID_RETWEET: Final[str] = "retweet"
TESTID_LIKE: Final[str] = "like"
TESTID_PRIMARY_COLUMN: Final[str] = "primaryColumn"
TESTID_EMPTY_STATE: Final[str] = "emptyState"
TESTID_CELL: Final[str] = "cellInnerDiv"

ARTICLE_SELECTOR: Final[str] = f'article[data-testid="{TESTID_TWEET}"]'
PRIMARY_COLUMN_SELECTOR: Final[str] = f'div[data-testid="{TESTID_PRIMARY_COLUMN}"]'

#: Text fragments X shows when it soft-blocks an unauthenticated or hot client.
THROTTLE_MARKERS: Final[tuple[str, ...]] = (
    "rate limit exceeded",
    "try again later",
    "something went wrong, but don",
    "retry",
    "unable to load",
)

LOGIN_WALL_MARKERS: Final[tuple[str, ...]] = (
    "sign in to x",
    "log in to twitter",
    "/i/flow/login",
)

# --------------------------------------------------------------------------- #
# Indian market vocabulary
# --------------------------------------------------------------------------- #
#: Index aliases mapped to a canonical symbol. Retail Indian FinTwit is loose
#: with naming ("bnf", "bank nifty", "banknifty" are the same instrument), and
#: collapsing the aliases is what makes per-instrument aggregation meaningful.
INDEX_ALIASES: Final[dict[str, str]] = {
    "nifty": "NIFTY50",
    "nifty50": "NIFTY50",
    "nifty 50": "NIFTY50",
    "sensex": "SENSEX",
    "banknifty": "BANKNIFTY",
    "bank nifty": "BANKNIFTY",
    "niftybank": "BANKNIFTY",
    "bnf": "BANKNIFTY",
    "finnifty": "FINNIFTY",
    "fin nifty": "FINNIFTY",
    "midcpnifty": "MIDCPNIFTY",
    "sensex50": "SENSEX",
    "nifty it": "NIFTYIT",
    "niftyit": "NIFTYIT",
}

#: Frequently discussed large caps. Used for ticker extraction and to weight
#: hashtag importance; not exhaustive by design — the top of the F&O universe
#: accounts for the overwhelming majority of retail chatter.
NSE_TICKERS: Final[frozenset[str]] = frozenset(
    {
        "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
        "ITC", "LT", "KOTAKBANK", "AXISBANK", "HINDUNILVR", "BAJFINANCE", "MARUTI",
        "ASIANPAINT", "TITAN", "SUNPHARMA", "TATAMOTORS", "TATASTEEL", "WIPRO",
        "HCLTECH", "ADANIENT", "ADANIPORTS", "ULTRACEMCO", "NESTLEIND", "POWERGRID",
        "NTPC", "ONGC", "COALINDIA", "JSWSTEEL", "GRASIM", "TECHM", "CIPLA",
        "DRREDDY", "DIVISLAB", "BPCL", "IOC", "HINDALCO", "BRITANNIA", "EICHERMOT",
        "HEROMOTOCO", "BAJAJ-AUTO", "APOLLOHOSP", "SBILIFE", "HDFCLIFE", "INDUSINDBK",
        "M&M", "SHRIRAMFIN", "TRENT", "BEL", "IRFC", "SUZLON", "YESBANK", "IDEA",
        "PNB", "BANKBARODA", "CANBK", "ZOMATO", "PAYTM", "IRCTC", "DMART", "DLF",
        "VEDL", "JIOFIN", "LICI", "PFC", "RECLTD", "HAL", "BHEL", "GAIL", "IEX",
    }
)

#: Bullish lexicon, weighted by how strongly the term commits the author to a
#: directional view. "buy" is weak (could be a question), "breakout" is strong.
#: Hinglish/Devanagari terms are included because a meaningful slice of Indian
#: FinTwit is code-mixed.
BULLISH_TERMS: Final[dict[str, float]] = {
    # Directional statements
    "bullish": 1.0, "long": 0.7, "buy": 0.6, "accumulate": 0.7, "positional buy": 0.85,
    "outperform": 0.75, "upgrade": 0.7, "hold": 0.25, "sip": 0.3,
    # Price action
    "breakout": 0.9, "rally": 0.85, "surge": 0.85, "gap up": 0.8, "uptrend": 0.85,
    "higher high": 0.8, "reversal up": 0.8, "bounce": 0.6, "recovery": 0.6,
    "all time high": 0.9, "ath": 0.8, "52 week high": 0.85, "support holding": 0.7,
    "upside": 0.7, "momentum": 0.5, "strong": 0.5, "green": 0.4,
    # Derivatives desk shorthand
    "call buying": 0.85, "long buildup": 0.9, "ce": 0.35,
    # Outcome claims
    "target achieved": 1.0, "beat estimates": 0.85, "record profit": 0.85,
    "multibagger": 0.8, "moon": 0.6,
    # Hinglish / Devanagari — a large slice of retail FinTwit is code-mixed
    "tezi": 0.8, "tejee": 0.8, "badhega": 0.7, "kharido": 0.7, "upar": 0.5,
    "तेजी": 0.8, "खरीद": 0.7, "ऊपर": 0.5, "मुनाफा": 0.6,
}

BEARISH_TERMS: Final[dict[str, float]] = {
    "sell": 0.6, "short": 0.7, "bearish": 1.0, "breakdown": 0.9, "crash": 1.0,
    "plunge": 0.9, "downside": 0.7, "stop loss hit": 0.9, "gap down": 0.8,
    "sl hit": 0.9, "put buying": 0.85, "pe": 0.35, "short buildup": 0.9,
    "lower low": 0.8, "downtrend": 0.85, "resistance": 0.4, "reversal down": 0.8,
    "dump": 0.8, "correction": 0.6, "weak": 0.5, "red": 0.4, "fall": 0.6,
    "52 week low": 0.85, "profit booking": 0.55, "sell off": 0.9, "selloff": 0.9,
    "downgrade": 0.75, "miss estimates": 0.8, "loss": 0.6, "panic": 0.9,
    "bloodbath": 1.0, "mandi": 0.8, "girega": 0.7, "neeche": 0.5, "becho": 0.7,
    "मंदी": 0.8, "गिरावट": 0.8, "नीचे": 0.5, "नुकसान": 0.6,
}

#: Hedges and negators. A tweet reading "not bullish" must not score bullish,
#: so the scorer flips polarity inside a small window after these tokens.
NEGATION_TERMS: Final[frozenset[str]] = frozenset(
    {"not", "no", "never", "isn't", "isnt", "aren't", "arent", "won't", "wont",
     "don't", "dont", "doesn't", "doesnt", "avoid", "without", "nahi", "mat", "नहीं"}
)

#: Terms that mark promotional/spam content rather than a market view. These do
#: not zero out a tweet, but they discount its contribution to the signal.
PROMOTIONAL_TERMS: Final[frozenset[str]] = frozenset(
    {"telegram", "whatsapp", "dm for", "join now", "free trial", "subscribe",
     "guaranteed", "sure shot", "100% accuracy", "paid group", "link in bio",
     "join channel", "refer code", "referral"}
)

#: NSE/BSE regular session in IST. Chatter inside these hours is materially
#: more informative than overnight noise, and the feature set says so.
MARKET_OPEN_IST: Final[tuple[int, int]] = (9, 15)
MARKET_CLOSE_IST: Final[tuple[int, int]] = (15, 30)
IST_OFFSET_MINUTES: Final[int] = 330

#: Engagement weights for the composite engagement score. A repost is a
#: stronger endorsement than a like; a reply is ambiguous (agreement or
#: argument) so it is discounted; views measure reach, not endorsement.
ENGAGEMENT_WEIGHTS: Final[dict[str, float]] = {
    "likes": 1.0,
    "reposts": 2.5,
    "replies": 1.2,
    "quotes": 2.0,
    "views": 0.02,
}

# --------------------------------------------------------------------------- #
# Parsing / storage
# --------------------------------------------------------------------------- #
#: X abbreviates large counts. Multipliers for the suffix form ("12.4K").
COUNT_SUFFIX_MULTIPLIERS: Final[dict[str, int]] = {
    "k": 1_000,
    "m": 1_000_000,
    "b": 1_000_000_000,
    "l": 100_000,      # lakh, occasionally rendered on the India locale
    "cr": 10_000_000,  # crore
}

MAX_TWEET_CHARS: Final[int] = 4000  # X Premium long-form ceiling we tolerate
SCHEMA_VERSION: Final[str] = "1.0.0"
