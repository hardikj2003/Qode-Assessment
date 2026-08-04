# Technical Approach

This document explains *why* the system is built the way it is. The README
covers what it does and how to run it; this covers the decisions, the
alternatives that were rejected, and the tradeoffs that were accepted.

---

## 1. Problem shape

Four constraints drove the design, and almost every decision below traces back
to one of them.

1. **No API.** Collection is browser automation against a hostile,
   JavaScript-rendered, virtualized timeline that actively resists it.
2. **A time-bounded target.** ≥2,000 tweets from a 24-hour window, in one run,
   without tripping rate limits — so the run is long, and long runs get
   interrupted.
3. **Adversarial, multilingual text.** Code-mixed Hindi/English, Devanagari,
   styled Unicode, emoji, and coordinated spam.
4. **The output is a trading signal.** It must be able to say "I don't know",
   and it must not be manipulable by whoever posts the most.

---

## 2. Architecture

### 2.1 Layering

```
main.py                        CLI: argument parsing, exit codes
  └── pipeline/                orchestration, timing, memory, error containment
        ├── scraper/           browser → RawTweet
        ├── preprocessing/     RawTweet → CleanTweet (+ dedup)
        ├── storage/           CleanTweet → Parquet / CSV / JSONL
        ├── analysis/          CleanTweet → features → signal
        └── visualization/     features + signal → charts
              └── models/, config/, utils/     (depended on by everything)
```

Dependencies point strictly downward. `analysis` does not import `scraper`;
`storage` does not import `analysis`. The practical payoff is that `analyze`
runs on a machine with no Chrome installed — Selenium is imported lazily, inside
the `collect` stage only.

### 2.2 Two record types, not one

`RawTweet` is what the parser can *honestly* extract; `CleanTweet` is the
normalised record that reaches storage.

The distinction that matters is **`None` versus `0`**. `RawTweet.engagement`
uses `int | None`, because "X did not render the like count" and "this tweet has
zero likes" are different facts. Collapsing them at parse time would silently
bias every engagement feature downward on tweets whose counts failed to render.
The coercion to zero happens once, explicitly, in the cleaner.

### 2.3 Stage isolation

Every stage runs inside `Pipeline._run_stage`, which records timing and memory,
catches exceptions, and — unless `fail_fast` is set — lets the run continue
degraded. A chart that fails to render must not discard 2,000 successfully
collected and stored tweets. There is a test for this
(`test_a_failing_stage_does_not_abort_the_run`).

### 2.4 A pinned reference time

The pipeline fixes "now" once at construction and shares it with the cleaner
(window and future-timestamp checks) and the feature extractor (recency decay).
Without it, two stages of the same run can disagree about how old a tweet is,
and replaying stored data is not reproducible. This was found by a test that
returned an empty frame because the cleaner's wall-clock window rejected fixture
data the rest of the pipeline accepted.

---

## 3. Data structures

| Structure | Where | Why |
|---|---|---|
| `set[str]` | seen tweet IDs | O(1) membership on the hot path; ~2 MB at 20k IDs |
| `deque(maxlen=500)` | recent IDs for browser-side filtering | Bounded FIFO — a `set` has no order to take a "recent" slice from |
| `dict[str, str]` | content hash → tweet ID | O(1) exact-duplicate lookup |
| Banded LSH (`list[defaultdict]`) | SimHash index | O(1) expected near-duplicate lookup vs O(n²) pairwise |
| `scipy.sparse.csr_matrix` | TF-IDF | ~1.3% density; the dense form is 600x larger |
| `pa.Table` / `pd.DataFrame` | storage and analysis | Columnar; vectorised operations; dictionary encoding |
| Frozen dataclasses (`slots=True`) | config, domain models | Immutable, hashable, thread-safe, ~100 bytes/object cheaper |
| `Counter` | hashtag frequency | O(total tags); `explode()` would materialise one row per tag |

**The `deque` deserves a note.** The first implementation passed
`list(seen_ids)[-400:]` into the browser as a "recent" window. Sets are
unordered, so that slice was arbitrary — the optimisation silently did nothing.
The fix separates the two jobs: an authoritative unordered `set` for
correctness, and a bounded ordered `deque` for the optimisation.

---

## 4. Complexity analysis

`n` = tweets, `t` = tokens per tweet, `V` = vocabulary, `b` = SimHash bits.

| Operation | Time | Space | Note |
|---|---|---|---|
| Harvest one viewport | O(a) | O(a) | `a` ≈ 20 articles; one WebDriver round trip |
| Parse one article | O(h) | O(h) | `h` = HTML size; `lxml`, GIL-releasing |
| Unicode normalisation | O(t) | O(t) | Single pass, precompiled patterns |
| Entity extraction | O(t) | O(k) | 4 regex sweeps, compiled once at import |
| SimHash fingerprint | O(t·b) | O(b) | ~1,600 int ops for a 25-token tweet |
| Exact dedup | O(1) | O(n) | Hash table |
| Near-dup query | O(B·s) ≈ O(1) | O(n·B) | `B`=8 bands, `s`=mean bucket size ≈ 2 |
| Hamming distance | O(1) | O(1) | `int.bit_count()` → popcount instruction |
| Lexicon scoring | O(t) | O(1) | Precomputed negator positions; no per-term lexicon scan |
| Feature extraction | O(n) | O(n·f) | Vectorised; `f`=14 float32 columns |
| TF-IDF fit | O(n·t) | O(nnz) | Sparse throughout |
| TruncatedSVD | O(nnz·k) | O(n·k) | Randomised SVD, `k`=96 |
| Bootstrap CI | O(B·m) | O(B·m) | Vectorised; `m` capped at 5,000 per bucket |
| Parquet write | O(n) | O(batch) | Buffered at `row_group_size` |
| Full pipeline | **O(n·t)** | **O(batch)** streaming | Measured at 100–154 µs/tweet |

Measured throughput (see `scripts/benchmark_storage.py`) shows cost per tweet
*falling* from 154 µs at 2,500 tweets to 100 µs at 25,000 as fixed costs
amortise.

### The one deliberate O(n²) avoidance

Near-duplicate detection is where a naive implementation dies. Comparing every
new document against all previous ones is 200 million comparisons at 20k
documents. The LSH index splits each 64-bit fingerprint into 8 bands of 8 bits
and indexes each band; two documents within a small Hamming distance must, with
high probability, agree exactly on at least one band, so only documents sharing
a band are ever compared.

Recall was simulated over 40,000 random bit-flip patterns rather than assumed:

| True Hamming distance | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|
| Recall (8 bands × 8 bits) | 1.000 | 1.000 | 1.000 | 0.996 | 0.856 |

The operating threshold of 6 sits inside the region of effectively perfect
recall. A 16-band configuration reaches 100% at every distance but produces
4-bit buckets — only 16 distinct values per band — so candidate lists degrade
toward linear scans. 4 bands is far too lossy (58% recall at distance 6). Eight
bands is the point where both properties hold.

---

## 5. Anti-bot strategy

Scope first: the goal is that ordinary public-timeline reading is not blocked
purely for being scripted. This is not an evasion toolkit — the session is a
normal logged-in browser, the traffic volume stays inside an enforced politeness
budget, and no attempt is made to defeat behavioural analysis.

### 5.1 Fingerprint surface

| Signal | Stock Selenium | Mitigation |
|---|---|---|
| `navigator.webdriver` | `true` | `--disable-blink-features=AutomationControlled` (at the Blink level, more robust than patching the property afterwards) |
| `window.chrome` | absent in headless | Injected |
| `navigator.plugins` | empty | Populated with the standard PDF viewers |
| `navigator.languages` | empty/default | `en-IN, en-GB, en-US, en` |
| WebGL vendor/renderer | `SwiftShader` | Intel strings |
| `cdc_*` window properties | present | Deleted |
| `hardwareConcurrency` / `deviceMemory` | 0 | 8 / 8 |
| Timezone | UTC | `Asia/Kolkata` — a client reading Indian market content on a UTC clock is an obvious mismatch |
| Automation infobar | shown | `excludeSwitches` |

Patches are installed via CDP `Page.addScriptToEvaluateOnNewDocument`, which
runs before any page script on every document including iframes. Executing the
same JavaScript after `driver.get()` is too late — detection code typically runs
in the document head.

### 5.2 Behavioural surface

Uniform delays are themselves a signal: a flat inter-request histogram is
trivially distinguishable from human behaviour.

- **Scroll pauses** are beta(2, 5)-distributed — clustered short with an
  occasional long pause, which is how people actually read a timeline.
- **Inter-action delays** are log-normal, matching observed human timing.
- **Scroll distance** is a viewport fraction with a random perturbation, so
  behaviour is consistent across window sizes but never a constant.
- **Jiggle:** occasional scroll-up-then-down. This looks like re-reading, and it
  also forces X to re-render cells a long uninterrupted scroll can skip — a rare
  case where the human-plausible behaviour is also the functionally useful one.
- **Viewport size** is jittered per session; identical dimensions correlate
  sessions.
- **The user agent is fixed per profile.** A UA that changes between requests
  within one session is a far stronger anomaly than any single UA value.

### 5.3 Rate limiting

Two mechanisms compose:

**Token bucket** sets steady-state pace and allows a short burst. Bursting
matters — loading a page and taking the first two screenshots in quick
succession looks *more* human than perfectly uniform requests, and a plain
sleep-between-actions limiter cannot express that.

**AIMD backoff** reacts to the server, using the same control law as TCP
congestion control and for the same reason: it converges on a fair share of an
unknown capacity without needing to know what that capacity is. On a throttle
signal the rate halves; recovery requires a streak of 8 clean interactions and
then restores only 15% of the base rate per step. Slow recovery is deliberate —
X's limiter has a long memory, and snapping back to full speed earns a second
block.

After 3 consecutive throttles the collector stops poking the endpoint entirely
and parks for 5 minutes. Continuing to retry a rate-limited endpoint extends the
block rather than shortening it.

### 5.4 Detection heuristic

X does not return an HTTP status the driver can see; it renders an error card
inside the timeline. The only available signal is the visible copy, so the check
is deliberately narrow: it only inspects the page when **no** articles are
present. Otherwise a tweet containing the words "try again later" would be
misread as a throttle. There is a test for exactly that false positive.

---

## 6. Concurrency

| Where | Mechanism | Why |
|---|---|---|
| HTML parsing | `ThreadPoolExecutor` (4 workers) | `lxml` releases the GIL, so this is real parallelism — and it runs while the browser sleeps between scrolls, so it is nearly free |
| Metrics / timings | `threading.Lock` | Worker threads write concurrently; the lock is held for one dict update |
| Rate limiter | `threading.Lock` | One limiter per host, shared across any future multi-worker collector |

**What is deliberately *not* concurrent.**

*Multiple browsers in one process.* Each Chrome instance costs 300–500 MB and
needs its own profile directory; more importantly, N browsers hitting X from one
IP is precisely the pattern rate limiting exists to catch. Parallel collection
belongs at the *process* level with separate egress, which is the horizontal
scaling story in §9.

*`ProcessPoolExecutor` for parsing.* Measured against threads, it lost:
pickling HTML strings across the process boundary costs more than the parse
itself at this batch size (~20 articles). It becomes worth revisiting only if
parsing moves to a separate service handling much larger batches.

*`asyncio` for collection.* Selenium's WebDriver protocol is synchronous, and
the workload is not I/O-concurrency-bound — it is bound by a politeness budget
that deliberately keeps concurrency at one. Async would add machinery and remove
nothing. It would be the right tool for a fan-out over many independent HTTP
endpoints; that is not this problem.

---

## 7. Memory optimisation

Peak RSS is 249 MB for a 3,000-tweet run and 242 MB for 25,000 — the pipeline is
close to flat in the data because the dominant cost is the imported libraries,
not the corpus.

| Technique | Saving |
|---|---|
| `float32` feature matrix | 50% vs float64 |
| `int16`/`int32` where the range allows | Up to 75% per column |
| Dictionary-encoded categoricals | `username` on 20k rows: ~1.1 MB → ~90 KB |
| Sparse TF-IDF | 20k × 20k dense float64 = 3.2 GB; CSR at 1.3% density ≈ 5 MB |
| `slots=True` dataclasses | ~100 bytes per object |
| Generators for cleaning and reading | Peak = one batch, not the corpus |
| `split_blocks` + `self_destruct` on Arrow→pandas | ~50% lower peak during conversion |
| Column projection on read | Unread Parquet columns are never decompressed |
| Pre-aggregation before plotting | Figure size bounded by chart resolution |

**Where the width choices actually matter.** `views` is `int64` while the other
counts are `int32`, because a viral post can exceed 2³¹ views and the overflow
would be silent. `char_count` is `int16` and is explicitly clamped in the
cleaner — the clamp is what stops a 40,000-character long-form post from
wrapping to a negative number.

Three complementary measurement tools are wired in, because no single one tells
the truth: `psutil` RSS (what gets you OOM-killed), `tracemalloc` (attributable
to a line, but blind to NumPy/Arrow buffers), and pandas `memory_usage(deep=True)`
(the only one that counts the Python string objects behind an `object` column).

---

## 8. Signal design

### 8.1 Why a domain lexicon

General sentiment models are trained on product reviews and social pleasantries
and are **directionally wrong** on market text. "Short" is neutral-to-positive
in general English and firmly bearish here. "Correction" is mildly negative
generally and a specific bearish term here. "Bull" and "bear" are animals. The
axis that matters is *directional*, not *emotional*.

The lexicon adds three things a keyword count misses:

- **Negation.** "not bullish" must not score bullish. Polarity flips within a
  3-token window after a negator, damped to 0.7 — "not bearish" is a weaker
  bullish claim than "bullish".
- **Intensity weights.** "bullish" (1.0) commits the author far more than "buy"
  (0.6), which is frequently a question.
- **Saturating conviction.** `log1p(matched weight) / log1p(token count)` — a
  tweet stuffed with twenty bullish words is not twenty times more informative
  than one making a single clear call. This is what stops keyword spam from
  dominating.

Hinglish (`tezi`, `mandi`, `girega`, `kharido`) and Devanagari are included
because a meaningful slice of Indian FinTwit is code-mixed and no English model
handles it.

### 8.2 Why LSA rather than pretrained embeddings

Pretrained embeddings have no vector for `banknifty`, `finnifty`, `CE`/`PE` or
`bnf` — precisely the tokens carrying the information. TruncatedSVD over TF-IDF
learns the corpus's own co-occurrence structure, so domain jargon and Hinglish
get real vectors. It runs in under a second on CPU, adds no download, and
captures ~68% of variance at 96 components on the sample corpus.

`TruncatedSVD` rather than `PCA` specifically because it accepts sparse input
without centring it — and centring is exactly what would densify the matrix and
blow up memory.

### 8.3 Composite construction

```
signal = 0.4·sentiment + 0.3·engagement + 0.2·keyword + 0.1·recency
```

Three properties are non-obvious and all three are load-bearing:

**Normalise before blending.** Engagement is unbounded and heavy-tailed;
sentiment is bounded in [-1, 1]. Blending raw values would make the "0.3"
engagement weight behave like 0.98. Robust (median/IQR) scaling rather than
z-scores, because a single 500k-view tweet moves the mean and standard deviation
enough to compress everything else toward zero.

**Engagement, keyword and recency are direction-free.** They amplify whatever
view a tweet expresses, so they take the sign of its sentiment. An
engagement-heavy tweet with no directional content contributes ~0 — which is
correct, and which a naive additive blend would get wrong by scoring it bullish.

**Credibility multiplies, it does not add.** A volume-spamming tip channel
should have its *entire* view discounted, not have low credibility partially
offset by high engagement — engagement is exactly what such an account
manufactures. The gate is floored at 0.35 so a low-credibility tweet is
discounted rather than erased.

The author-frequency penalty is the anti-manipulation mechanism: an account
posting 60 times in the window is a broadcaster, not sixty independent opinions.
Without it the aggregate is trivially gameable by volume.

### 8.4 Calibration is a design activity

Two constants were set by measurement, and both had a first guess that was
wrong:

**The near-duplicate threshold.** An initial value of 3 (with trigram shingles)
caught nothing; a later configuration removed 47% of a corpus into which only 7%
duplication had been injected. Measuring 45 pairs of distinct-but-similar market
tweets gave a minimum distance of 9 and a median of 30, against true spam
reposts at 4–9. The threshold of 6 produced zero false merges across all 45
distinct pairs. The gap between 6 and 9 is the entire safety margin, which is
why the config comment says not to raise it casually.

**The credibility base.** The first version centred credibility at 0.5, which
made the median tweet pass the gate at ~0.52 and compressed the whole signal
distribution toward zero — 69 of 73 buckets read "neutral" for reasons that had
nothing to do with the market. Recentring at 0.80 (credibility is a *discount on
bad actors*, not a tax on everyone) roughly doubled signal standard deviation
and more than doubled the count of directional buckets. There is now a test,
`test_credibility_is_not_crushed_for_ordinary_tweets`, guarding it.

### 8.5 Confidence intervals and the discipline of saying "no"

Bootstrap percentile intervals, not `±1.96·SE`. The per-tweet distribution
inside a bucket is skewed, often bimodal (a genuinely divided market), and
small-sampled, so the normal approximation is wrong in both width and position.
Bootstrapping assumes nothing about the distribution.

A bucket is called directional **only when the whole interval sits on one side
of zero**. Sparse buckets produce wide intervals; wide intervals straddle zero;
straddling zero means neutral. In the sample run this leaves 6 of 49 buckets
directional. That is the intended behaviour: a signal that always has an opinion
is worse than useless for trading, because it cannot distinguish conviction from
noise.

---

## 9. Scaling path

### Already true at 10x

Streaming generators, buffered writes, O(1) deduplication, bounded plotting,
date-partitioned storage with row-group statistics. Going from 2,000 to 20,000
tweets is a config change, and `test_scaling_to_20k_is_configuration_only`
asserts it.

### The real ceilings

| Limit | Bites at | Fix |
|---|---|---|
| Seen-ID set is O(n) in memory | ~10⁷ IDs (~1 GB) | Bloom filter (accepting false-positive drops) or Redis. `estimated_memory_bytes` exists so this is a measured decision |
| One browser | ~5k tweets/hour | Horizontal: shard queries across workers, each with its own profile, egress and rate limiter |
| Single-process orchestration | Multi-machine | Queue-based: work queue of `(query, cursor)` tasks, workers publishing to a stream, a separate consumer cleaning and storing |
| Shared TF-IDF vocabulary | Distributed vectorisation | `hashing_vectorize()` is already implemented — no vocabulary, single pass, embarrassingly parallel; the cost is losing the dimension→term mapping |
| Local filesystem | Multi-consumer | The Parquet layout is already object-store compatible |

### Cloud shape

Collectors on separate instances, each with its own egress and X session; SQS or
Kafka between collection and processing; processing containers scaling on queue
depth; Parquet on S3 partitioned by date, queried with Athena; the JSON
execution report shipped to CloudWatch or Grafana.

Nothing in the current design blocks this. The stage boundaries in
`Pipeline` are already where the queues would go, and the raw JSONL journal is
already the natural queue payload.

---

## 10. Tradeoffs accepted

| Decision | Cost | Why it is right here |
|---|---|---|
| Lexicon over a learned model | Lower ceiling; manual maintenance | No labelled Indian-market corpus exists; the lexicon is interpretable and correct on the terms that matter |
| Precision-first deduplication | Loose near-duplicates survive | Deleting a real tweet is worse than keeping a near-duplicate |
| Token-level SimHash | Order-insensitive | Order sensitivity pushes near-duplicate distances past the range where the LSH index keeps recall — and reordering is itself a spam evasion we want to catch |
| Threads, not processes, for parsing | Bounded by GIL release | Measured: pickling HTML costs more than the parse at this batch size |
| One browser | Throughput ceiling | N browsers from one IP is what rate limiting exists to catch |
| Keeping both `content` and `content_clean` | ~2x text storage | They answer different questions; a few MB per 20k tweets |
| Arrow list columns, not a join table | Slightly awkward in CSV | Median 2–3 items per row; keeps a tweet a single row |
| No trading-holiday calendar | Rare misclassification | The calendar rots annually; the feature is a soft weight |
| CSV export capped at 200k rows | Not a full export | CSV is for eyeballing; Parquet is the dataset |
| Headful Chrome by default | Needs a display | Headless is materially more detectable |

---

## 11. What I would do next, in order

1. **Backtest against NSE data.** Join the signal to 5-minute bars; measure
   information coefficient and decay horizon. Everything above is a *plausible*
   signal; this is what would make it a *measured* one, and its absence is the
   biggest honest gap in the project.
2. **Label a sample and fine-tune MuRIL or IndicBERT.** Use the lexicon as the
   baseline to beat, and keep it as the fallback.
3. **Distributed collection**, as in §9 — the design already anticipates it.
4. **Per-ticker aggregation.** Extraction is already there; only the aggregation
   key changes.
5. **Bot-network detection.** Cluster authors by posting time and content
   similarity; the SimHash index already holds most of what this needs.
