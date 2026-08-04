"""Parse an X timeline ``<article>`` element into a :class:`RawTweet`.

Kept completely free of Selenium. The collector hands over raw HTML strings and
this module turns them into domain objects, which buys three things:

* the parser is unit-testable against saved fixtures, with no browser;
* parsing runs in a thread pool off the scroll loop (it is CPU-bound C code
  inside lxml, so it releases the GIL and genuinely parallelises);
* when X changes its DOM, exactly one module needs to change.

Extraction leans on ``data-testid`` attributes rather than CSS classes. X ships
hashed, per-build class names — any selector built on them breaks within days —
whereas the testids have been stable for years.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Final

from bs4 import BeautifulSoup, Tag

from src.config.constants import (
    COUNT_SUFFIX_MULTIPLIERS,
    MAX_TWEET_CHARS,
    TESTID_LIKE,
    TESTID_REPLY,
    TESTID_RETWEET,
    TESTID_TWEET_TEXT,
    TESTID_USER_NAME,
    X_BASE_URL,
)
from src.models.tweet import EngagementMetrics, RawTweet
from src.utils.logging_config import get_logger
from src.utils.text import (
    collapse_whitespace,
    extract_cashtags,
    extract_hashtags,
    extract_mentions,
    extract_urls,
    normalize_unicode,
)

__all__ = ["TweetParseError", "parse_article", "parse_count", "parse_many"]

logger = get_logger(__name__)

#: ``/<user>/status/<id>`` — the canonical permalink shape.
_STATUS_HREF_RE: Final[re.Pattern[str]] = re.compile(r"^/([A-Za-z0-9_]{1,15})/status/(\d+)")

#: aria-labels look like "1,234 Likes. Like" or "12 replies". The count is the
#: leading number; the noun tells us which metric when the testid is missing.
_ARIA_COUNT_RE: Final[re.Pattern[str]] = re.compile(
    r"([\d.,]+)\s*(?:K|M|B)?\s*(repl|repost|retweet|like|view|bookmark|quote)", re.IGNORECASE
)

_COUNT_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"^([\d,]+(?:\.\d+)?)\s*(k|m|b|l|cr)?$", re.IGNORECASE
)

#: X renders these HTML entities for the "·" separators and NBSPs.
_ANALYTICS_HREF_RE: Final[re.Pattern[str]] = re.compile(r"/status/\d+/analytics")


class TweetParseError(ValueError):
    """Raised when an article element cannot yield a usable tweet."""


def parse_count(raw: str | None) -> int | None:
    """Convert X's abbreviated count text to an integer.

    Handles ``"1,234"``, ``"12.4K"``, ``"3.1M"`` and the India-locale ``"2L"`` /
    ``"1.2Cr"`` forms. Returns ``None`` for absent or unparseable input — the
    caller must be able to tell "no likes" from "like count not rendered".
    """
    if raw is None:
        return None
    text = collapse_whitespace(raw).replace(" ", "")
    if not text:
        return None
    match = _COUNT_TOKEN_RE.match(text)
    if not match:
        return None
    number, suffix = match.groups()
    try:
        value = float(number.replace(",", ""))
    except ValueError:  # pragma: no cover - regex already constrains the shape
        return None
    if suffix:
        value *= COUNT_SUFFIX_MULTIPLIERS[suffix.lower()]
    return int(value)


def _first_tag(node: Tag, selector: str) -> Tag | None:
    found = node.select_one(selector)
    return found if isinstance(found, Tag) else None


def _extract_permalink(article: Tag) -> tuple[str, str] | None:
    """Return ``(username, tweet_id)`` from the article's status permalink.

    The timestamp anchor is preferred because on a retweet the *first* status
    link in the DOM can belong to the retweeter's header rather than the tweet.
    """
    time_tag = article.find("time")
    if isinstance(time_tag, Tag):
        anchor = time_tag.find_parent("a")
        if isinstance(anchor, Tag):
            match = _STATUS_HREF_RE.match(str(anchor.get("href") or ""))
            if match:
                return match.group(1), match.group(2)

    for anchor in article.find_all("a", href=True):
        match = _STATUS_HREF_RE.match(str(anchor["href"]))
        if match:
            return match.group(1), match.group(2)
    return None


def _extract_timestamp(article: Tag) -> datetime | None:
    """Read the ISO-8601 ``datetime`` attribute of the ``<time>`` element.

    X always emits an absolute UTC timestamp there, even when the visible text
    says "2h". Parsing the relative text instead would be both lossy and
    locale-dependent, so it is never attempted.
    """
    time_tag = article.find("time")
    if not isinstance(time_tag, Tag):
        return None
    raw = time_tag.get("datetime")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        logger.debug("unparseable timestamp attribute: %r", raw)
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _extract_display_name(article: Tag) -> str:
    block = _first_tag(article, f'div[data-testid="{TESTID_USER_NAME}"]')
    if block is None:
        return ""
    # The block contains display name, @handle and the timestamp, separated by
    # "·". The display name is everything before the first "@".
    text = collapse_whitespace(block.get_text(separator=" ", strip=True))
    handle_index = text.find("@")
    candidate = text[:handle_index] if handle_index > 0 else text
    return collapse_whitespace(candidate)[:100]


def _extract_content(article: Tag) -> str:
    """Reassemble tweet text from its inline spans.

    X splits a tweet across many nodes: plain spans, ``<a>`` for links and tags,
    and ``<img alt="🚀">`` for emoji. A naive ``get_text()`` drops every emoji
    (they are image alt text) and welds adjacent words together. Walking the
    children explicitly is the only way to reconstruct the original string.
    """
    node = _first_tag(article, f'div[data-testid="{TESTID_TWEET_TEXT}"]')
    if node is None:
        return ""

    parts: list[str] = []
    for element in node.descendants:
        if isinstance(element, Tag):
            if element.name == "img":
                alt = element.get("alt")
                if isinstance(alt, str) and alt:
                    parts.append(alt)
            elif element.name == "br":
                parts.append("\n")
            continue
        text = str(element)
        if text:
            parts.append(text)

    # Strip only the outer whitespace introduced by HTML indentation; interior
    # newlines are authored content and are preserved.
    return normalize_unicode("".join(parts)).strip()[:MAX_TWEET_CHARS]


def _extract_engagement(article: Tag) -> EngagementMetrics:
    """Pull the four action-bar counts plus the view count.

    Two sources are combined. The action buttons carry a ``data-testid`` and an
    ``aria-label`` with the exact (unabbreviated) number, which is preferred.
    Views live in a separate analytics link with no testid, so they are matched
    by href pattern and fall back to the aria-label sweep.
    """
    counts: dict[str, int | None] = {
        "replies": None,
        "reposts": None,
        "likes": None,
        "quotes": None,
        "views": None,
    }

    testid_to_field = {
        TESTID_REPLY: "replies",
        TESTID_RETWEET: "reposts",
        TESTID_LIKE: "likes",
        "unretweet": "reposts",
        "unlike": "likes",
    }
    for testid, field_name in testid_to_field.items():
        button = _first_tag(article, f'[data-testid="{testid}"]')
        if button is None:
            continue
        label = button.get("aria-label")
        if isinstance(label, str):
            match = _ARIA_COUNT_RE.search(label)
            if match:
                counts[field_name] = parse_count(match.group(1)) or 0
                continue
        # No aria-label: fall back to the rendered digits inside the button.
        counts[field_name] = parse_count(button.get_text(strip=True))

    for anchor in article.find_all("a", href=True):
        if _ANALYTICS_HREF_RE.search(str(anchor["href"])):
            label = anchor.get("aria-label")
            source = label if isinstance(label, str) else anchor.get_text(strip=True)
            match = _ARIA_COUNT_RE.search(source or "")
            counts["views"] = parse_count(match.group(1)) if match else parse_count(source)
            break

    if counts["views"] is None:
        # Newer builds fold views into the group aria-label alongside the rest.
        group = _first_tag(article, 'div[role="group"][aria-label]')
        if group is not None:
            label = str(group.get("aria-label") or "")
            for match in _ARIA_COUNT_RE.finditer(label):
                if match.group(2).lower().startswith("view"):
                    counts["views"] = parse_count(match.group(1))
                    break

    return EngagementMetrics(**counts)


def _detect_flags(article: Tag, content: str) -> tuple[bool, bool, bool]:
    """Return ``(is_retweet, is_reply, is_verified)``.

    Retweets and replies are detected from the social-context banner X renders
    above the tweet body ("X reposted", "Replying to @y") rather than from the
    text, because the text of a repost is identical to the original.
    """
    is_retweet = content.startswith("RT @")
    is_reply = False

    context = _first_tag(article, '[data-testid="socialContext"]')
    if context is not None:
        label = context.get_text(" ", strip=True).lower()
        if "repost" in label or "retweet" in label:
            is_retweet = True

    for span in article.find_all("span"):
        text = span.get_text(" ", strip=True).lower()
        if text.startswith("replying to"):
            is_reply = True
            break

    is_verified = bool(
        article.select_one('[data-testid="icon-verified"]')
        or article.select_one('svg[aria-label*="Verified"]')
    )
    return is_retweet, is_reply, is_verified


def parse_article(
    html: str,
    *,
    source_query: str = "",
    collected_at: datetime | None = None,
) -> RawTweet:
    """Parse one ``<article data-testid="tweet">`` fragment.

    Args:
        html: outer HTML of a single article element.
        source_query: search term the article was harvested under; recorded for
            provenance and per-query yield metrics.
        collected_at: harvest time; defaults to now.

    Returns:
        A populated :class:`RawTweet`.

    Raises:
        TweetParseError: when identity, timestamp or content cannot be read.
            Callers treat this as a skip-and-count, not a fatal error — a
            fraction of articles in any timeline are ads or malformed cells.
    """
    soup = BeautifulSoup(html, "lxml")
    article = soup.find("article") or soup
    if not isinstance(article, Tag):  # pragma: no cover - defensive
        raise TweetParseError("no article element in fragment")

    permalink = _extract_permalink(article)
    if permalink is None:
        raise TweetParseError("no status permalink found")
    username, tweet_id = permalink

    timestamp = _extract_timestamp(article)
    if timestamp is None:
        raise TweetParseError(f"no parseable timestamp for tweet {tweet_id}")

    content = _extract_content(article)
    if not content.strip():
        raise TweetParseError(f"empty content for tweet {tweet_id}")

    is_retweet, is_reply, is_verified = _detect_flags(article, content)

    lang_node = _first_tag(article, f'div[data-testid="{TESTID_TWEET_TEXT}"][lang]')
    lang = str(lang_node.get("lang")) if lang_node is not None else None

    return RawTweet(
        tweet_id=tweet_id,
        username=username.lower(),
        display_name=_extract_display_name(article),
        timestamp=timestamp,
        content=content,
        url=f"{X_BASE_URL}/{username}/status/{tweet_id}",
        engagement=_extract_engagement(article),
        hashtags=extract_hashtags(content),
        mentions=extract_mentions(content),
        cashtags=extract_cashtags(content),
        urls=extract_urls(content),
        is_retweet=is_retweet,
        is_reply=is_reply,
        is_verified=is_verified,
        lang=lang,
        source_query=source_query,
        collected_at=collected_at or datetime.now(UTC),
    )


def parse_many(
    fragments: list[str],
    *,
    source_query: str = "",
    collected_at: datetime | None = None,
) -> tuple[list[RawTweet], int]:
    """Parse a batch, tolerating individual failures.

    Returns:
        ``(tweets, failure_count)``. Failures are logged at DEBUG — in a normal
        run a few percent of articles are unparseable (promoted posts, deleted
        content), and surfacing each one at WARNING would bury the real signal.
    """
    tweets: list[RawTweet] = []
    failures = 0
    for fragment in fragments:
        try:
            tweets.append(
                parse_article(fragment, source_query=source_query, collected_at=collected_at)
            )
        except TweetParseError as error:
            failures += 1
            logger.debug("skipping unparseable article: %s", error)
        except Exception as error:  # noqa: BLE001 - one bad node must not kill a batch
            failures += 1
            logger.warning("unexpected parse failure: %s", error, exc_info=True)
    return tweets, failures
