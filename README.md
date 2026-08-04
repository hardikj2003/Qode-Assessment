# Market Intelligence

A data collection and analysis system that turns Indian equity market chatter on
Twitter/X into quantitative trading signals.

The pipeline scrapes tweets with Selenium (no paid APIs, no Twitter API), cleans
and deduplicates them, stores them as partitioned Parquet, converts the text
into numerical features, and combines those into a composite directional signal
with bootstrap confidence intervals.

```
scrape ──▶ clean & dedupe ──▶ Parquet ──▶ features ──▶ signal + CI ──▶ charts
                │                              │
                └── raw JSONL journal          └── TF-IDF / LSA embeddings
                    (replayable audit trail)
```

---

## Quick start

```bash
git clone <repository-url> && cd market-intelligence
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# End-to-end on generated fixture data — no browser, no credentials, ~20s
python main.py demo
```

That writes charts to `output/figures/`, a CSV to `output/tweets.csv`, the
aggregated signal to `output/signals.parquet`, and an execution report to
`output/reports/`.

> **`demo` runs on fabricated data.** It exists so the pipeline is reproducible
> without X credentials — nothing it produces is real market data. Its journals
> are written to `data/raw/synthetic/` and are excluded from every analysis
> unless explicitly requested, so generated tweets can never silently blend
> into a real corpus. Use `collect` or `run` for real collection.

For real collection you need an X session. Log in once, by hand:

```bash
python main.py login          # opens a browser; log in at your own pace
python main.py collect --target 2000
```

The session is stored in the persistent Chrome profile, so `login` is a
one-time step. Automated login is also supported (`cp .env.example .env`, then
set `X_USERNAME`/`X_PASSWORD`), but X frequently interposes a captcha or
identity challenge that no script can answer — `login` is the reliable path.

---

## Contents

- [Why it is built this way](#why-it-is-built-this-way)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Running](#running)
- [Configuration](#configuration)
- [Text-to-signal](#text-to-signal)
- [Sample output](#sample-output)
- [Performance](#performance)
- [Scalability](#scalability)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future work](#future-work)

---

## Why it is built this way

Four constraints shaped nearly every decision:

**No API access.** Collection is browser automation against a hostile,
JavaScript-rendered, virtualized timeline. That forces harvest-as-you-scroll,
DOM-change resilience, and a politeness budget that is enforced rather than
hoped for.

**A 24-hour window with a 2,000-tweet floor.** The run has to survive
interruption, so every stage is checkpointed and resumable.

**Indian market text.** The corpus is code-mixed Hindi/English with Devanagari,
styled Unicode, emoji, and domain jargon (`CE`/`PE`, `BNF`, `tezi`) that no
general-purpose NLP model has seen. Off-the-shelf sentiment is not merely
suboptimal here — it is directionally wrong on terms like "short" and
"correction".

**The output is a trading signal.** That sets the bar for honesty: the system
must be able to say "no directional information" and must not be manipulable by
whoever posts most.

---

## Architecture

### Collection

The hard part is that X's timeline is **virtualized** — only ~20 article
elements exist in the DOM at any moment, and cells are destroyed as they scroll
away. Scrolling to the bottom and then reading the DOM yields the last screen
only.

| Problem | Approach |
|---|---|
| Virtualized DOM | Harvest after every scroll step, before the cells are destroyed |
| `StaleElementReferenceException` | Extract all articles in **one** `execute_script` call — the DOM cannot change mid-script, so the batch is internally consistent. One round trip instead of N. |
| Rate limiting | Token bucket for pace + AIMD backoff on throttle signals, escalating to a full cooldown |
| Bot detection | Persistent profile, CDP fingerprint patches, log-normal inter-action delays, beta-distributed scroll pauses |
| Interruption | Atomic JSON checkpoint + append-only seen-ID log; `--fresh` to override |
| DOM churn | Selectors keyed on `data-testid`, never on X's hashed class names |

Parsing is deliberately separated from Selenium: the collector hands raw HTML
strings to a pure-Python parser that runs in a thread pool. `lxml` releases the
GIL, so parsing genuinely parallelises — and it happens while the browser is
sleeping between scrolls, so it is nearly free.

### Deduplication

Three tiers, cheapest first, because retail FinTwit is heavily duplicated and
duplicates let one coordinated group dominate the aggregate signal.

| Tier | Catches | Cost |
|---|---|---|
| Tweet ID | the same post seen twice | O(1) |
| Content hash | byte-identical normalised text | O(1) |
| SimHash + LSH | near-identical text (spam reposts with edits) | O(1) expected |

The SimHash tier uses a banded LSH index (8 bands × 8 bits) rather than
pairwise comparison, which would be O(n²) — 200 million comparisons at 20k
documents. Simulated recall at the operating threshold of 6 bits is ~100%.

**Domain blocking.** Candidates are only compared when they reference the same
instruments. Templated tip tweets are structurally near-identical across
different stocks — `Buy RELIANCE above 2950 SL 2900` and `Buy TCS above 3900 SL
3850` measure a Hamming distance of 9 — and merging them would silently delete
genuinely distinct trade calls. This was found by calibration, not assumed:
across 45 pairs of distinct-but-similar market tweets the minimum observed
distance was 9, which is the entire safety margin above the threshold of 6.

### Storage

Partitioned Parquet (`collection_date=YYYY-MM-DD`), zstd, 50k-row row groups,
dictionary encoding on low-cardinality columns. A raw JSONL journal is written
*before* cleaning as a replayable audit trail — so a cleaning-rule change costs
a five-minute re-run rather than another hour of scraping.

---

## Project structure

```
market-intelligence/
├── src/
│   ├── scraper/          # driver, session, scrolling, parsing, checkpointing
│   │   ├── driver_factory.py   Chrome construction + persistent profile
│   │   ├── stealth.py          CDP fingerprint patches
│   │   ├── session.py          login, cookie persistence, TOTP
│   │   ├── scroller.py         virtualized-DOM harvest loop
│   │   ├── parser.py           HTML → RawTweet (no Selenium; unit-tested)
│   │   ├── rate_limiter.py     token bucket + AIMD backoff
│   │   ├── checkpoint.py       atomic resume state
│   │   └── collector.py        orchestrates the above
│   ├── preprocessing/    # cleaning, normalisation, deduplication
│   ├── storage/          # Parquet writer, CSV export, repository facade
│   ├── analysis/         # lexicon, features, vectorisers, signals
│   ├── visualization/    # theme, memory-efficient sampling, charts
│   ├── pipeline/         # orchestration + execution report
│   ├── models/           # dataclasses + Arrow schema
│   ├── config/           # typed settings, YAML defaults, domain constants
│   └── utils/            # logging, retry, timing, metrics, memory, text
├── tests/                # 247 tests
├── scripts/              # fixture generator, benchmarks
├── notebooks/
├── data/
│   ├── raw/              # real collection journals
│   │   └── synthetic/    # quarantined fixture data from `demo`
│   ├── processed/        # partitioned Parquet dataset
│   └── checkpoints/      # resume state, cookies
├── output/               # figures, CSV, signals, run reports
└── logs/
```

---

## Installation

Requires **Python 3.12+**. Real collection also needs Chrome or Chromium —
Selenium Manager resolves a matching chromedriver automatically.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # or requirements-dev.txt for tests + lint
```

Credentials are optional but strongly recommended: X throttles logged-out
search hard enough that 2,000 tweets is not reachable anonymously. The pipeline
detects this, warns, and continues in a degraded state rather than failing.

```bash
cp .env.example .env
```

---

## Running

```bash
python main.py demo                     # fixture data, end to end, ~20s
python main.py login                    # log in to X by hand (one-time)
python main.py collect --target 2000    # scrape only
python main.py analyze                  # re-analyse stored data (offline, fast)
python main.py analyze --from-journal   # re-clean from the raw journal
python main.py run --target 20000       # everything
python main.py inspect                  # summarise the stored dataset
```

Useful flags:

| Flag | Effect |
|---|---|
| `--headless` | run Chrome headless (more detectable; prefer headful) |
| `--fresh` | ignore the checkpoint and start over |
| `--queries "#nifty50" "#banknifty"` | override the search terms |
| `--hours 12` | narrow the lookback window |
| `--max-runtime 3600` | hard stop; the pipeline continues with what it has |
| `--config prod.yaml` | merge a config file over the defaults |
| `--timeout 600` | (`login` only) how long to wait for you to finish |
| `--profile-memory` | per-stage tracemalloc |

`collect` and `analyze` are separate commands on purpose. Collection is slow and
network-bound; analysis is fast and offline. Splitting them means iterating on
the signal logic costs seconds, not another scrape.

Exit codes: `0` success · `1` partial (a stage failed, the run continued) ·
`2` usage/config error · `130` interrupted.

---

## Configuration

Three layers, later winning over earlier:

1. `src/config/default.yaml`
2. `--config path/to/override.yaml`
3. environment variables — `MI__<SECTION>__<KEY>`

```bash
MI__SCRAPER__TARGET_TWEETS=20000 MI__STORAGE__COMPRESSION=zstd python main.py run
```

Config is parsed into frozen dataclasses, so a typo fails at start-up with a
named key rather than surfacing as `None` three stages into a 90-minute run.
Signal weights are validated to sum to 1 at load time.

---

## Text-to-signal

### Features

Fourteen engineered features across five groups. Everything is vectorised over
the whole frame; the only Python loops left are the two that genuinely cannot
be expressed as array operations.

| Group | Features | Why |
|---|---|---|
| Sentiment | polarity, intensity, bullish/bearish hits | Domain lexicon with negation handling and intensity weights |
| Engagement | score, velocity | `log1p` first — engagement is Pareto-distributed and one viral tweet would otherwise swamp a thousand others |
| Topical | keyword score, hashtag importance, mentions | Hashtag importance is inverse-frequency weighted: `#nifty50` (40% of the corpus) carries less information than `#finnifty` (2%) |
| Author | frequency penalty, credibility | Posting frequency enters **negatively** — 60 posts in the window is a bot, not 60 opinions |
| Temporal | recency decay, market-hours weight | Exponential decay with a 6h half-life; chatter ages fast |

**Why a domain lexicon rather than a pretrained model.** General sentiment
models are trained on reviews and social pleasantries. "Short" is
neutral-to-positive in general English and firmly bearish here; "correction" is
mildly negative generally and a specific bearish market term here. The axis
that matters is *directional*, not *emotional*, and the two diverge often
enough that a general model adds noise. The lexicon also covers Hinglish
(`tezi`, `mandi`, `girega`) and Devanagari, which no English model handles.

Embeddings come from TruncatedSVD over TF-IDF (LSA) rather than a pretrained
model — deliberately. Pretrained embeddings have no vector for `banknifty`,
`finnifty` or `CE`/`PE`, which are precisely the tokens carrying information.
SVD learns the corpus's own co-occurrence structure, runs in under a second on
CPU, and needs no download.

### Composite signal

```
signal = 0.4·sentiment + 0.3·engagement + 0.2·keyword + 0.1·recency
```

Every component is normalised to a common range before blending — engagement is
unbounded and heavy-tailed while sentiment is bounded in [-1, 1], so blending
raw values would make the "0.3" weight mean something closer to 0.98 in
practice. Robust (median/IQR) scaling is used rather than z-scores, because
every distribution here is heavy-tailed.

Engagement, keyword and recency are *direction-free*: they amplify whatever view
a tweet expresses, so they take the sign of its sentiment. An engagement-heavy
tweet with no directional content contributes ~0, which is correct.

Credibility and content quality **multiply** the blend rather than adding a
term. A volume-spamming tip channel should have its entire view discounted, not
have low credibility partially offset by high engagement — engagement is exactly
what such an account manufactures.

### Confidence intervals

Bootstrap percentile intervals (2,000 resamples), not the normal approximation:
the per-tweet distribution inside a bucket is skewed, often bimodal (a genuinely
divided market), and small-sampled, so `±1.96·SE` is wrong in both width and
position. The resample is vectorised — one `(B, n)` index matrix and one mean
along an axis.

**A bucket is only called directional when the whole interval sits on one side
of zero.** Sparse buckets produce wide intervals; wide intervals straddle zero;
straddling zero means neutral. In the sample run, 6 of 49 buckets were
directional — the system declining to call the other 43 is the feature, not a
shortfall.

---

## Sample output

From `python main.py demo --count 3000 --seed 42` (fabricated fixture data):

```
  STAGE                     STATUS       SECONDS
  ----------------------------------------------
  process                   ok              0.46
  features                  ok              0.03
  signals                   ok              0.07
  vectorize                 ok              0.06
  visualize                 ok             20.61
  export                    ok              0.03

  METRICS
  clean.records_in                         3,000
  clean.exact_duplicates                     565
  clean.near_duplicates                      837
  clean.records_out                        1,366
  storage.rows_written                     1,366

  PEAK MEMORY  249.2 MiB
```

Signal summary:

```json
{
  "tweets": 1366,
  "overall_signal": 0.0278,
  "overall_ci": [0.0164, 0.0391],
  "overall_direction": "bullish",
  "bullish_tweets": 658, "bearish_tweets": 478, "neutral_tweets": 230,
  "buckets": 49, "directional_buckets": 6,
  "mean_ci_width": 0.126
}
```

Storage: 1,366 rows → **131 KB** on disk (98.2 bytes/row), 4.44x compression,
1.82 MB in memory. The collected window spans exactly 24 hours.

### Charts

All eight are written as interactive HTML to `output/figures/`, with optional
PNG export.

| | |
|---|---|
| ![Hourly activity](docs/screenshots/hourly_activity.png) | ![Signal timeline](docs/screenshots/signal_timeline.png) |
| **Hourly activity** — market hours highlighted | **Signal timeline** — with the 95% CI band |
| ![Sentiment](docs/screenshots/sentiment_distribution.png) | ![Signal distribution](docs/screenshots/signal_distribution.png) |
| **Sentiment distribution** — diverging scale | **Composite signal distribution** |

Also generated: tweet frequency, hashtag frequency, top accounts, and
engagement-vs-sentiment.

The palette was validated with a colour-vision-deficiency checker (worst
adjacent-pair ΔE 9.2 deutan in light mode, 9.4 in dark, against a target of 8).
Colour never carries meaning alone — every encoding also has a legend or direct
labels.

---

## Performance

Measured with `python -m scripts.benchmark_storage` on an M-series Mac.

**Parquet codecs**, 1,178 rows × 35 columns:

| Codec | Size | Write | Read |
|---|---|---|---|
| none | 388.6 KB | 13.2 ms | 14.7 ms |
| snappy | 166.8 KB | 3.2 ms | 1.3 ms |
| gzip | 117.6 KB | 10.4 ms | 1.4 ms |
| **zstd** | **115.0 KB** | 4.1 ms | 1.3 ms |

zstd is 31% smaller than snappy *and* faster in both directions on this schema,
so the usual size-versus-speed tradeoff does not arise.

**Pipeline throughput:**

| Raw tweets | Clean | clean | features | signals | vectorize | RSS | µs/tweet |
|---|---|---|---|---|---|---|---|
| 2,500 | 1,165 | 0.27s | 0.03s | 0.04s | 0.06s | 175 MB | 154 |
| 10,000 | 2,904 | 1.19s | 0.05s | 0.04s | 0.08s | 197 MB | 135 |
| 25,000 | 4,987 | 2.25s | 0.09s | 0.05s | 0.13s | 242 MB | 100 |

Per-tweet cost *falls* with scale (fixed costs amortise), and 10x the data costs
~1.4x the memory. Collection, not analysis, is the bottleneck — by design: the
politeness budget is the binding constraint, not CPU.

### Optimisation decisions

| Decision | Rationale |
|---|---|
| Bulk `execute_script` harvest | One WebDriver round trip per scroll instead of ~20 at 5-15 ms each; also immune to mid-batch re-renders |
| ThreadPoolExecutor for parsing | `lxml` releases the GIL, so this is real parallelism, hidden behind the mandatory scroll delays |
| Banded LSH for near-duplicates | O(1) expected vs O(n²) pairwise |
| `int.bit_count()` for Hamming distance | CPython 3.10+ builtin backed by a popcount instruction |
| Sparse TF-IDF end to end | A 20k × 20k dense float64 matrix is 3.2 GB; the CSR form is ~5 MB |
| `TruncatedSVD`, not `PCA` | Accepts sparse input without centring it — centring is what would densify the matrix |
| float32 throughout the feature matrix | Half the memory; nothing needs 15 digits of a score in [-1, 1] |
| Dictionary-encoded Parquet columns | `username` on a 20k-row sample drops ~1.1 MB → ~90 KB, and group-bys operate on integers |
| Vectorised bootstrap | One `(2000, n)` index matrix and one axis-mean, not a Python loop |
| Pre-aggregate before plotting | Figure size bounded by chart resolution, not dataset size |
| Buffered Parquet writes | One row group per flush, not per row |
| Buffered checkpoint flushes | Thousands of syscalls become tens |

---

## Scalability

**Going from 2,000 to 20,000 tweets is configuration only**, and there is a test
asserting it:

```bash
MI__SCRAPER__TARGET_TWEETS=20000 MI__SCRAPER__MAX_RUNTIME_SECONDS=21600 python main.py run
```

What already holds at 10x:

- **Streaming everywhere.** `iter_tweets`, `clean_stream` and `iter_batches`
  are generators; peak memory is one batch, not the corpus.
- **Buffered writes.** The Parquet writer flushes at `row_group_size`.
- **Bounded plotting.** Charts pre-aggregate or reservoir-sample.
- **O(1) deduplication.** The LSH index does not degrade with corpus size.
- **Partitioned storage.** Date partitioning plus row-group statistics let
  readers skip whole files.

What would need to change beyond ~10⁶ tweets:

| Limit | Fix |
|---|---|
| Seen-ID set is O(n) in memory (~2 MB at 20k, ~1 GB at 10⁷) | Bloom filter or Redis set — `CheckpointStore.estimated_memory_bytes` exists so this is a measured decision, not a guess |
| One browser is the throughput ceiling | Horizontal scaling: shard queries across workers, each with its own profile and rate limiter |
| Single-process orchestration | Queue-based: a work queue of `(query, cursor)` tasks, workers publishing to a stream, a separate consumer doing cleaning and storage |
| Vocabulary must be shared to compare vectors | `hashing_vectorize()` is already implemented for exactly this — no vocabulary, single pass, embarrassingly parallel |
| Local filesystem | The Parquet layout is already object-store compatible; point it at S3/GCS and query with Athena/BigQuery unchanged |

A cloud deployment would be: collectors on separate instances (each with a
residential egress and its own X session), Kafka or SQS between collection and
processing, processing on a container that scales with queue depth, Parquet on
S3 partitioned by date, and the run report shipped to CloudWatch or Grafana.
Nothing in the current design blocks that; the stage boundaries are already
where the queues would go.

---

## Testing

```bash
pytest                              # 247 tests, ~4s
pytest --cov=src --cov-report=term-missing
ruff check src tests main.py        # clean
mypy src
```

Coverage is 90%+ on every module that does not require a browser. The
browser-dependent modules are tested through a fake WebDriver
(`tests/test_scroller.py`) covering stale-element recovery, bottom detection and
throttle detection — the logic that is expensive to debug against a live site.

Tests are deterministic by construction: fixed seeds, a pinned reference time,
and `tmp_path` for anything touching disk.

Three tests exist specifically as regression guards for bugs found during
development:

- `test_price_levels_keep_tweets_distinct` — two trades at different levels must
  not merge
- `test_longest_alias_consumes_its_span` — "bank nifty" must not also report
  NIFTY50
- `test_credibility_is_not_crushed_for_ordinary_tweets` — an over-eager
  credibility gate silently compresses every downstream signal toward zero

---

## Troubleshooting

**The browser opens and closes after a second, collecting nothing.**
Almost always an unauthenticated session. Run `python main.py login` first. If a
previous run left a stale checkpoint, clear it with `python main.py collect
--fresh` (a run that collects nothing now clears its own state automatically, so
this should not recur).

**"no credentials supplied; continuing anonymously".**
Expected without `.env`. X restricts logged-out search heavily and the
2,000-tweet target is not reachable that way. Use `python main.py login`.

**"every configured query is marked exhausted; nothing to do".**
A stale checkpoint from a failed run. `python main.py collect --fresh` clears it.

**"resuming run ...: 231/100 tweets already collected", then it exits.**
A *previous* run met its target and its counter blocked the new one. Fixed:
a completed run now starts a fresh run automatically while keeping the seen-ID
set, so repeated `collect` calls stay incremental rather than re-harvesting.

**Chrome fails to start with "user data directory is already in use".**
A previous chromedriver did not exit. Close any stray Chrome windows, or delete
`.browser_profile/` — you will need to `login` again.

**Login succeeds but collection still returns nothing.**
X may have changed its DOM. The parser is isolated in
[parser.py](src/scraper/parser.py) and tested against
[saved fixtures](tests/fixtures/); re-save a current article's outer HTML there
to see which selector broke.

---

## Limitations

**Collection depends on X's DOM.** Selectors use `data-testid`, which is the
most stable hook available, but a sufficiently large redesign will break
parsing. The parser is isolated in one module and tested against saved fixtures
so the blast radius is small.

**Anonymous yield is low.** Without credentials, X restricts logged-out search
enough that the 2,000-tweet target is not realistically reachable.

**Near-duplicate detection is weak on very short tweets.** With few tokens, one
added word moves a large fraction of the fingerprint's bits. This is inherent to
SimHash, is documented, and is tested
(`test_short_texts_are_inherently_noisier`). The threshold is deliberately set
for precision: keeping a loose near-duplicate is cheaper than deleting a real
tweet.

**The lexicon is hand-built.** It covers the vocabulary that dominates Indian
FinTwit but is not exhaustive, and it has no word-sense disambiguation. It is
also not learned from labelled data, because no labelled Indian-market corpus
was available.

**Market holidays are not modelled.** The NSE holiday calendar changes annually
and hard-coding it would rot silently; weekends are handled, holidays are not.
The feature is a soft weight, so a handful of misclassified tweets per year is
immaterial.

**The signal is not validated against returns.** It is a sentiment aggregate, not
a backtested strategy. No claim is made that it predicts price — establishing
that needs aligned market data and a walk-forward backtest, which is out of
scope here.

**Committed sample outputs are from generated fixture data.** They demonstrate
the pipeline, not real market conditions.

---

## Future work

- **Backtest against NSE data.** Join the signal to 5-minute bars and measure
  information coefficient and decay horizon. This is the single most valuable
  next step: it turns a plausible signal into a measured one.
- **Learned sentiment.** Fine-tune a multilingual model (MuRIL or IndicBERT,
  both trained on Indian languages) on a hand-labelled sample, and use the
  lexicon as the baseline to beat.
- **Distributed collection.** Sharded workers behind a queue, as sketched above.
- **Streaming mode.** The architecture is already incremental; a long-running
  service with a sliding window is a scheduler away.
- **Entity-level signals.** Per-ticker rather than per-index aggregates — the
  extraction is already there, only the aggregation key changes.
- **Bot-network detection.** Cluster authors by posting time and content
  similarity; the SimHash index already contains most of what this needs.

---

## Licence

MIT — see [LICENSE](LICENSE).

Collection is subject to X's Terms of Service. This project uses only the
public web interface with the operator's own credentials, at a deliberately
conservative request rate. Use it in accordance with the applicable terms and
with local law.
