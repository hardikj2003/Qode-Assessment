#!/usr/bin/env python3
"""Generate a synthetic tweet corpus for testing and demos.

**This is a fixture generator, not a data source.** Everything it produces is
fabricated. It exists so that the pipeline, the tests and the committed sample
outputs can be exercised without X credentials, a browser, or a live network —
which is what makes CI possible and lets a reviewer reproduce the analysis in
one command.

Nothing here is presented as, or should be mistaken for, real market data. The
committed artefacts under ``output/`` are generated from this script and are
labelled as such; the real collection path is ``main.py collect``.

The generator deliberately reproduces the awkward properties of the real feed,
because a clean corpus would not exercise the code that matters:

* Pareto-distributed engagement (a few viral posts, a long tail of zeros)
* duplicate and near-duplicate spam from tip channels
* code-mixed Hindi/English and Devanagari
* styled-Unicode emphasis and emoji
* a diurnal posting rhythm concentrated around market hours
* a minority of tweets outside the 24-hour window
"""

from __future__ import annotations

import argparse
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.models.tweet import EngagementMetrics, RawTweet

# --------------------------------------------------------------------------- #
# Corpus vocabulary
# --------------------------------------------------------------------------- #
_INSTRUMENTS = [
    ("#nifty50", "Nifty", 24_000, 25),
    ("#banknifty", "BankNifty", 52_000, 60),
    ("#sensex", "Sensex", 79_000, 90),
    ("#finnifty", "FinNifty", 23_000, 30),
    ("#niftybank", "Nifty Bank", 52_000, 60),
]

_STOCKS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "TATAMOTORS",
    "ADANIENT", "ITC", "AXISBANK", "LT", "BHARTIARTL", "MARUTI", "SUZLON", "IRFC",
]

_BULLISH_TEMPLATES = [
    "{tag} strong breakout above {level}, momentum favours upside. Target {target} {emoji}",
    "Long buildup visible in {name} {strike} CE. Bullish while {support} holds {emoji}",
    "{name} rally continues, {level} was the trigger. Accumulate on dips {tag}",
    "Buy {stock} above {price}, SL {sl}, target {target}. {tag} #intraday",
    "{name} gap up opening expected tomorrow. Uptrend intact above {support} {tag}",
    "{stock} at 52 week high, strong momentum. Positional buy {tag}",
    "{tag} me tezi hai, {level} ke upar band. Kal aur upar jayega {emoji}",
    "{name} में जबरदस्त तेजी, {level} के ऊपर खरीदारी करें {tag}",
]

_BEARISH_TEMPLATES = [
    "{tag} breakdown below {level}, bearish momentum building. Downside to {target}",
    "Short buildup in {name} {strike} PE. Weak below {support} {emoji}",
    "{name} selloff continues, {level} broken decisively. Avoid longs {tag}",
    "Sell {stock} below {price}, SL {sl}, target {target}. {tag} #intraday",
    "{name} gap down likely, downtrend confirmed under {support} {tag}",
    "{stock} SL hit, booking loss. Weak structure {tag}",
    "{tag} me mandi hai, {level} ke neeche gaya. Girega aur {emoji}",
    "{name} में गिरावट, {level} के नीचे टूटा {tag}",
]

_NEUTRAL_TEMPLATES = [
    "{name} range bound between {support} and {level}. Waiting for a breakout {tag}",
    "{tag} flat session, no clear direction. Sitting on cash today",
    "{name} consolidating near {level}. Expiry week volatility expected {tag}",
    "What are your views on {stock} at current levels? {tag}",
    "{name} closed at {level}, mixed signals from sector indices {tag}",
]

_SPAM_TEMPLATES = [
    "Join our telegram channel for free {tag} intraday tips. Guaranteed profit! Link in bio",
    "100% accuracy calls on {tag}. DM for paid group. Sure shot targets daily",
    "Free trial for {tag} option tips. Join now, limited seats! #trading",
]

_EMOJI = ["🚀", "📈", "📉", "🔥", "💰", "⚡", "🎯", "🐂", "🐻", "💎"]

_HANDLES = [
    "nsedeepak", "marketguruji", "optionwala", "chartwizard", "niftyking",
    "traderashish", "bazaarbulls", "swingtrader_in", "quantdesk", "fnoexpert",
]


def _build_username(rng: random.Random) -> tuple[str, str, bool]:
    """Pick an author, biased so a minority of accounts post most of the volume.

    Real FinTwit follows this shape closely, and it is what the author-frequency
    penalty in the feature extractor exists to handle.
    """
    if rng.random() < 0.35:  # heavy posters
        author_id = rng.randint(0, 14)
        return f"trader_{author_id:02d}", f"Trader {author_id:02d}", author_id < 3
    author_id = rng.randint(15, 320)
    return f"user_{author_id:03d}", f"Market User {author_id}", False


def _engagement(rng: random.Random) -> EngagementMetrics:
    """Pareto-distributed engagement with a realistic proportion of zeros."""
    if rng.random() < 0.42:  # the silent majority
        likes = rng.randint(0, 4)
    else:
        # Pareto alpha ~1.16 reproduces the observed 80/20 concentration.
        likes = int(min(rng.paretovariate(1.16) * 6, 45_000))

    reposts = int(likes * rng.uniform(0.05, 0.30))
    replies = int(likes * rng.uniform(0.02, 0.18))
    quotes = int(reposts * rng.uniform(0.0, 0.35))
    views = int(likes * rng.uniform(35, 220)) + rng.randint(20, 900)

    # Views are frequently not rendered on older tweets.
    return EngagementMetrics(
        replies=replies,
        reposts=reposts,
        likes=likes,
        quotes=quotes,
        views=views if rng.random() > 0.22 else None,
    )


def _timestamp(rng: random.Random, now: datetime, lookback_hours: int) -> datetime:
    """Sample a posting time with a market-hours-weighted diurnal rhythm."""
    # 8% of tweets deliberately fall outside the window, so the collector's
    # cutoff logic and the cleaner both get exercised.
    if rng.random() < 0.08:
        return now - timedelta(hours=rng.uniform(lookback_hours, lookback_hours + 12))

    for _ in range(12):
        age = rng.uniform(0, lookback_hours)
        candidate = now - timedelta(hours=age)
        ist = candidate + timedelta(minutes=330)
        # Accept market-hours slots readily, off-hours rarely.
        in_session = ist.weekday() < 5 and (9 * 60 + 15) <= (ist.hour * 60 + ist.minute) <= (15 * 60 + 30)
        if in_session or rng.random() < 0.25:
            return candidate
    return now - timedelta(hours=rng.uniform(0, lookback_hours))


def _render(rng: random.Random, template: str) -> tuple[str, str]:
    """Fill a template and return ``(content, source_query)``."""
    tag, name, base, step = rng.choice(_INSTRUMENTS)
    level = base + rng.randint(-12, 12) * step
    text = template.format(
        tag=tag,
        name=name,
        level=f"{level:,}",
        target=f"{level + rng.randint(2, 12) * step:,}",
        support=f"{level - rng.randint(2, 10) * step:,}",
        strike=f"{level // step * step:,}",
        stock=rng.choice(_STOCKS),
        price=f"{rng.randint(200, 4000):,}",
        sl=f"{rng.randint(180, 3900):,}",
        emoji=rng.choice(_EMOJI),
    )

    if rng.random() < 0.30:
        text += f" @{rng.choice(_HANDLES)}"
    if rng.random() < 0.22:
        text += f" {rng.choice(['#trading', '#stockmarket', '#optionstrading', '#sharemarket'])}"
    if rng.random() < 0.12:
        text += " https://t.co/" + "".join(rng.choices("abcdefghijkmnpqrstuvwxyz0123456789", k=10))
    if rng.random() < 0.06:
        # Styled-Unicode emphasis, as used for emphasis on X.
        text = text.replace("Nifty", "𝗡𝗶𝗳𝘁𝘆").replace("BankNifty", "𝗕𝗮𝗻𝗸𝗡𝗶𝗳𝘁𝘆")

    return text, tag


def generate(
    count: int,
    *,
    seed: int = 42,
    lookback_hours: int = 24,
    duplicate_rate: float = 0.07,
    now: datetime | None = None,
) -> list[RawTweet]:
    """Generate ``count`` synthetic raw tweets.

    Args:
        count: number of records to produce.
        seed: RNG seed; the same seed always yields the same corpus, which is
            what makes the committed sample outputs reproducible.
        lookback_hours: width of the sampling window.
        duplicate_rate: share of records that repeat or lightly mutate an
            earlier one, so the deduplicator has something to find.

    Returns:
        A list of :class:`RawTweet` in chronological order.
    """
    rng = random.Random(seed)
    reference = now or datetime.now(UTC)
    tweets: list[RawTweet] = []
    tweet_id = 1_810_000_000_000_000_000

    # Directional mix: modestly bullish overall, as retail chatter tends to be.
    populations = (
        (_BULLISH_TEMPLATES, 0.40),
        (_BEARISH_TEMPLATES, 0.28),
        (_NEUTRAL_TEMPLATES, 0.25),
        (_SPAM_TEMPLATES, 0.07),
    )

    for _ in range(count):
        tweet_id += rng.randint(1, 900)

        if tweets and rng.random() < duplicate_rate:
            # Reuse an earlier body, sometimes with a cosmetic mutation, from a
            # different handle — exactly what coordinated tip channels do.
            source = rng.choice(tweets[-200:])
            content = source.content
            if rng.random() < 0.5:
                content = content + rng.choice(["", " !!", " 🔥", " sure shot"])
            source_query = source.source_query
        else:
            roll = rng.random()
            cumulative = 0.0
            templates = _NEUTRAL_TEMPLATES
            for population, share in populations:
                cumulative += share
                if roll <= cumulative:
                    templates = population
                    break
            content, source_query = _render(rng, rng.choice(templates))

        username, display_name, verified = _build_username(rng)
        timestamp = _timestamp(rng, reference, lookback_hours)

        tweets.append(
            RawTweet(
                tweet_id=str(tweet_id),
                username=username,
                display_name=display_name,
                timestamp=timestamp,
                content=content,
                url=f"https://x.com/{username}/status/{tweet_id}",
                engagement=_engagement(rng),
                is_retweet=rng.random() < 0.05,
                is_reply=rng.random() < 0.12,
                is_verified=verified,
                lang="hi" if any("ऀ" <= c <= "ॿ" for c in content) else "en",
                source_query=source_query,
                collected_at=reference,
            )
        )

    tweets.sort(key=lambda t: t.timestamp)
    return tweets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=2500, help="number of tweets")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/tweets_sample.jsonl"),
        help="destination JSONL journal",
    )
    args = parser.parse_args()

    from src.config.settings import load_config
    from src.storage.repository import TweetRepository

    config = load_config()
    repository = TweetRepository(config.storage, run_id="sample")
    tweets = generate(args.count, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out != repository.raw_journal_path:
        repository.raw_journal_path.unlink(missing_ok=True)
    stats = repository.append_raw(tweets)

    print(f"generated {len(tweets)} synthetic tweets -> {stats.path}")
    print(f"  window: {tweets[0].timestamp.isoformat()} .. {tweets[-1].timestamp.isoformat()}")
    print("  NOTE: this data is fabricated, for testing and demonstration only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
