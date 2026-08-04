"""Text primitives shared by the cleaner, the parser and the analysers.

All regexes are compiled once at import. Building a pattern per call is the
single most common performance mistake in a text pipeline: at 20k documents
with ~8 patterns each, recompilation alone costs seconds.

Unicode handling is explicit rather than incidental. Indian FinTwit mixes
Latin, Devanagari, emoji, and — importantly — mathematical alphanumeric
symbols, because "𝗕𝗨𝗬 𝗡𝗜𝗙𝗧𝗬" is a common styling trick that would otherwise
tokenise into garbage and silently escape every keyword lexicon.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Final, Literal

__all__ = [
    "collapse_whitespace",
    "count_emoji",
    "extract_cashtags",
    "extract_hashtags",
    "extract_mentions",
    "extract_urls",
    "has_devanagari",
    "normalize_unicode",
    "simhash",
    "strip_emoji",
    "strip_urls",
    "tokenize",
]

# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #
# Hashtags: X allows letters (any script), digits and underscore, but a tag may
# not be all digits.
#
# `\w` alone is NOT sufficient for Indian-language tags. Python's `\w` matches
# what `str.isalnum()` accepts, and Devanagari vowel signs (matras such as
# U+093F ि) are category Mn — non-alphanumeric — so `#निफ्टी` truncates at the
# first matra and yields "न". The Devanagari block is therefore added to the
# class explicitly. The same applies to the combining diacritics used by the
# other Indic scripts, so their ranges are included too.
_INDIC_MARKS = (
    "ऀ-ॿ"  # Devanagari (Hindi, Marathi)
    "ঀ-৿"  # Bengali
    "਀-੿"  # Gurmukhi
    "઀-૿"  # Gujarati
    "஀-௿"  # Tamil
    "ఀ-౿"  # Telugu
    "ಀ-೿"  # Kannada
    "ഀ-ൿ"  # Malayalam
)
_HASHTAG_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\w&/])#([\w{_INDIC_MARKS}]*[^\W\d_][\w{_INDIC_MARKS}]*)", re.UNICODE
)
_MENTION_RE: Final[re.Pattern[str]] = re.compile(r"(?<![\w&/])@(\w{1,15})\b")
_CASHTAG_RE: Final[re.Pattern[str]] = re.compile(r"(?<![\w&/])\$([A-Za-z][A-Za-z0-9.\-&]{0,14})\b")
_URL_RE: Final[re.Pattern[str]] = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_RETWEET_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^RT\s+@\w{1,15}\s*:\s*")
_DEVANAGARI_RE: Final[re.Pattern[str]] = re.compile(r"[ऀ-ॿ]")
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"[^\W\d_][\wऀ-ॿ]*(?:'[^\W\d_]+)?|\d+(?:\.\d+)?", re.UNICODE
)

#: Emoji, pictographs, transport symbols, flags, dingbats, variation selectors
#: and ZWJ. Built as one alternation so a single pass handles the whole set.
_EMOJI_RE: Final[re.Pattern[str]] = re.compile(
    "["
    "\U0001f300-\U0001f5ff"  # symbols & pictographs
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f680-\U0001f6ff"  # transport & map
    "\U0001f700-\U0001f77f"  # alchemical
    "\U0001f900-\U0001f9ff"  # supplemental symbols
    "\U0001fa00-\U0001faff"  # extended-A
    "\U00002600-\U000026ff"  # misc symbols
    "\U00002700-\U000027bf"  # dingbats
    "\U0001f1e6-\U0001f1ff"  # regional indicators (flags)
    "\U00002190-\U000021ff"  # arrows
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U0001f018-\U0001f270"
    "\U0000200d"             # zero-width joiner
    "\U000023e9-\U000023fa"  # media controls
    "]+"
)

#: Zero-width and bidirectional control characters. These are invisible, break
#: string equality for otherwise identical tweets, and are a favourite of
#: copy-paste spam rings — stripping them materially improves deduplication.
#: Written as escapes on purpose: literal invisible characters in source are
#: unreviewable and get silently mangled by editors that normalise on save.
_INVISIBLE_RE: Final[re.Pattern[str]] = re.compile(
    "["
    "\u00ad"                # soft hyphen
    "\u200b-\u200f"         # zero-width space/non-joiner/joiner, LTR/RTL marks
    "\u202a-\u202e"         # bidi embedding and override
    "\u2060-\u2064"         # word joiner, invisible operators
    "\ufeff"                # BOM / zero-width no-break space
    "]"
)

#: Codepoint offsets for the styled Latin blocks X users apply for emphasis.
#: Each tuple is (block_start, ascii_start, length).
_STYLED_LATIN_BLOCKS: Final[tuple[tuple[int, int, int], ...]] = (
    (0x1D400, ord("A"), 26), (0x1D41A, ord("a"), 26),  # bold
    (0x1D434, ord("A"), 26), (0x1D44E, ord("a"), 26),  # italic
    (0x1D468, ord("A"), 26), (0x1D482, ord("a"), 26),  # bold italic
    (0x1D5A0, ord("A"), 26), (0x1D5BA, ord("a"), 26),  # sans-serif
    (0x1D5D4, ord("A"), 26), (0x1D5EE, ord("a"), 26),  # sans-serif bold
    (0x1D670, ord("A"), 26), (0x1D68A, ord("a"), 26),  # monospace
    (0x1D7CE, ord("0"), 10), (0x1D7EC, ord("0"), 10),  # bold / sans-bold digits
)

_STYLED_LATIN_MAP: Final[dict[int, str]] = {
    block_start + offset: chr(ascii_start + offset)
    for block_start, ascii_start, length in _STYLED_LATIN_BLOCKS
    for offset in range(length)
}


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def normalize_unicode(
    text: str, *, form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFKC"
) -> str:
    """Canonicalise a tweet's text.

    Three steps, in order:

    1. Fold styled Latin ("𝗕𝗨𝗬") back to ASCII. Done *before* NFKC because NFKC
       handles most but not all of these blocks consistently across Python
       versions, and a lexicon miss here is a silent scoring failure.
    2. Apply the requested normal form. NFKC (compatibility composition) is
       right for search-like text: it unifies full-width forms, ligatures and
       superscripts that are visually identical to a reader.
    3. Drop zero-width and bidi control characters.

    Devanagari combining marks survive intact — NFKC composes them correctly and
    stripping them would destroy the word.
    """
    if not text:
        return ""
    folded = text.translate(_STYLED_LATIN_MAP)
    normalized = unicodedata.normalize(form, folded)
    return _INVISIBLE_RE.sub("", normalized)


def collapse_whitespace(text: str) -> str:
    """Collapse every run of whitespace (including newlines) to one space."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def strip_urls(text: str) -> str:
    return _URL_RE.sub(" ", text)


def strip_emoji(text: str) -> str:
    return _EMOJI_RE.sub("", text)


def strip_retweet_prefix(text: str) -> str:
    """Remove a leading ``RT @user:`` marker, keeping the quoted body."""
    return _RETWEET_PREFIX_RE.sub("", text, count=1)


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def count_emoji(text: str) -> int:
    """Count emoji characters (not clusters).

    Cluster counting would need full grapheme segmentation; the character count
    is a perfectly good proxy for the "how decorated is this tweet" feature it
    feeds, at a fraction of the cost.
    """
    return sum(len(match.group()) for match in _EMOJI_RE.finditer(text))


# --------------------------------------------------------------------------- #
# Entity extraction
# --------------------------------------------------------------------------- #
def extract_hashtags(text: str, *, lowercase: bool = True) -> tuple[str, ...]:
    """Hashtags in order of appearance, de-duplicated, without the ``#``.

    Lower-casing is on by default so ``#Nifty50`` and ``#nifty50`` aggregate
    together — they are the same topic and treating them separately fragments
    every frequency count downstream.
    """
    seen: dict[str, None] = {}
    for match in _HASHTAG_RE.finditer(text):
        tag = match.group(1)
        seen.setdefault(tag.lower() if lowercase else tag, None)
    return tuple(seen)


def extract_mentions(text: str, *, lowercase: bool = True) -> tuple[str, ...]:
    """@-mentions in order of appearance, de-duplicated, without the ``@``."""
    seen: dict[str, None] = {}
    for match in _MENTION_RE.finditer(text):
        handle = match.group(1)
        seen.setdefault(handle.lower() if lowercase else handle, None)
    return tuple(seen)


def extract_cashtags(text: str) -> tuple[str, ...]:
    """``$SYMBOL`` cashtags, upper-cased."""
    seen: dict[str, None] = {}
    for match in _CASHTAG_RE.finditer(text):
        seen.setdefault(match.group(1).upper(), None)
    return tuple(seen)


def extract_urls(text: str) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for match in _URL_RE.finditer(text):
        seen.setdefault(match.group(0).rstrip(".,);"), None)
    return tuple(seen)


def tokenize(text: str, *, lowercase: bool = True) -> list[str]:
    """Split into word and number tokens.

    Punctuation is dropped, contractions are kept whole, and numbers survive as
    tokens because price levels ("24500 CE") carry real meaning in this domain.
    """
    source = text.lower() if lowercase else text
    return _TOKEN_RE.findall(source)


# --------------------------------------------------------------------------- #
# SimHash
# --------------------------------------------------------------------------- #
def simhash(text: str, *, bits: int = 64, shingle_size: int = 1) -> int:
    """Charikar SimHash fingerprint of ``text``.

    Near-duplicate detection on this dataset is not optional: pump-and-dump
    rings post the same call from dozens of handles with a word swapped, and
    exact hashing catches none of it.

    **Why token-level (``shingle_size=1``) by default.** Multi-word shingles
    preserve word order, which sounds strictly better, but it pushes the
    distance between genuine near-duplicates from ~4-11 bits to ~10-15 bits
    (measured on hand-built pairs from this domain). The deduplicator's LSH
    index only retains near-perfect recall below ~8 bits, so order-sensitive
    shingles would force a threshold at which the index stops working. Order
    insensitivity is also the *right* semantics for spam: reordering a
    boilerplate tip is exactly the evasion we want to catch. Callers that need
    order sensitivity can raise ``shingle_size`` and the threshold together.

    Complexity is O(n · bits) time for n shingles and O(bits) space. With
    ``bits=64`` and a ~25-token tweet that is ~1,600 integer operations, so the
    whole corpus fingerprints in well under a second.

    Args:
        text: input, expected to be already normalised.
        bits: fingerprint width; must be a multiple of 8. 64 is standard.
        shingle_size: words per shingle; 1 means bag-of-words.

    Returns:
        Unsigned integer fingerprint in ``[0, 2**bits)``.
    """
    if bits % 8 != 0 or bits <= 0:
        raise ValueError(f"bits must be a positive multiple of 8, got {bits}")
    tokens = tokenize(text)
    if not tokens:
        return 0

    if len(tokens) < shingle_size:
        shingles = [" ".join(tokens)]
    else:
        shingles = [
            " ".join(tokens[i : i + shingle_size])
            for i in range(len(tokens) - shingle_size + 1)
        ]

    mask = (1 << bits) - 1
    vector = [0] * bits
    for shingle in shingles:
        # blake2b at the exact digest width we need; no truncation arithmetic.
        digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=bits // 8).digest()
        value = int.from_bytes(digest, "big") & mask
        for position in range(bits):
            vector[position] += 1 if (value >> position) & 1 else -1

    fingerprint = 0
    for position in range(bits):
        if vector[position] > 0:
            fingerprint |= 1 << position
    return fingerprint


def hamming_distance(left: int, right: int) -> int:
    """Bit distance between two fingerprints.

    ``int.bit_count`` is a CPython 3.10+ builtin backed by a popcount
    instruction — orders of magnitude faster than the ``bin(x).count('1')``
    idiom this replaces.
    """
    return (left ^ right).bit_count()
