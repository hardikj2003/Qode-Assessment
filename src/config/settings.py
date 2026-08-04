"""Typed configuration loading.

The whole application reads its settings from one immutable :class:`AppConfig`
tree built here. Three layers are merged, later winning over earlier:

1. ``src/config/default.yaml`` — checked-in baseline.
2. An optional user YAML passed on the CLI.
3. Environment variables named ``MI__<SECTION>__<KEY>``.

Frozen dataclasses are used rather than raw dicts so that a typo in a config
key fails at start-up with a clear ``TypeError`` instead of silently producing
``None`` three stages into a 90-minute run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin

import yaml

__all__ = [
    "AppConfig",
    "AnalysisConfig",
    "LoggingConfig",
    "PipelineConfig",
    "PreprocessingConfig",
    "ScraperConfig",
    "StorageConfig",
    "VisualizationConfig",
    "load_config",
]

ENV_PREFIX = "MI__"
ENV_DELIMITER = "__"
DEFAULT_CONFIG_PATH = Path(__file__).with_name("default.yaml")



# --------------------------------------------------------------------------- #
# Leaf sections
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class RateLimitConfig:
    """Token-bucket parameters plus the adaptive backoff envelope."""

    capacity: int = 12
    refill_per_second: float = 0.55
    backoff_base_seconds: float = 8.0
    backoff_max_seconds: float = 420.0
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.35


@dataclass(frozen=True, slots=True)
class RetryConfig:
    """Exponential-backoff policy for the ``@retry`` decorator."""

    max_attempts: int = 4
    base_delay: float = 2.0
    max_delay: float = 60.0
    multiplier: float = 2.0
    jitter_ratio: float = 0.4


@dataclass(frozen=True, slots=True)
class ScraperConfig:
    queries: tuple[str, ...] = ("#nifty50", "#sensex", "#banknifty", "#intraday")
    target_tweets: int = 2000
    lookback_hours: int = 24
    max_runtime_seconds: int = 5400
    headless: bool = False
    window_size: tuple[int, int] = (1512, 982)
    page_load_timeout: int = 45
    element_timeout: int = 20
    scroll_pause_range: tuple[float, float] = (1.4, 3.1)
    scroll_step_ratio: float = 0.82
    max_scrolls_per_query: int = 220
    empty_scroll_patience: int = 6
    rotate_after_new_tweets: int = 180
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    cooldown_after_throttles: int = 3
    cooldown_seconds: int = 300
    profile_dir: str = ".browser_profile"
    parse_workers: int = 4
    checkpoint_every: int = 100


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    min_content_chars: int = 3
    drop_retweet_prefix: bool = True
    near_duplicate_threshold: int = 6
    simhash_bits: int = 64
    simhash_shingle_size: int = 1
    language_hint: str = "auto"
    lookback_hours: int = 24
    enforce_lookback_window: bool = True


@dataclass(frozen=True, slots=True)
class StorageConfig:
    root: str = "data"
    raw_subdir: str = "raw"
    processed_subdir: str = "processed"
    checkpoint_subdir: str = "checkpoints"
    dataset_name: str = "tweets"
    compression: str = "zstd"
    row_group_size: int = 50_000
    partition_by: tuple[str, ...] = ("collection_date",)
    write_csv: bool = True
    csv_max_rows: int = 200_000

    @property
    def raw_dir(self) -> Path:
        return Path(self.root) / self.raw_subdir

    @property
    def processed_dir(self) -> Path:
        return Path(self.root) / self.processed_subdir

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.root) / self.checkpoint_subdir


@dataclass(frozen=True, slots=True)
class TfidfConfig:
    max_features: int = 20_000
    min_df: int = 2
    max_df: float = 0.85
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    n_components: int = 96
    random_state: int = 42


@dataclass(frozen=True, slots=True)
class SignalWeights:
    """Composite-signal mixing weights. Validated to sum to 1."""

    sentiment: float = 0.4
    engagement: float = 0.3
    keyword: float = 0.2
    recency: float = 0.1

    def __post_init__(self) -> None:
        total = self.sentiment + self.engagement + self.keyword + self.recency
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"signal weights must sum to 1.0, got {total:.6f}")

    def as_dict(self) -> dict[str, float]:
        return {
            "sentiment": self.sentiment,
            "engagement": self.engagement,
            "keyword": self.keyword,
            "recency": self.recency,
        }


@dataclass(frozen=True, slots=True)
class SignalConfig:
    weights: SignalWeights = field(default_factory=SignalWeights)
    recency_half_life_hours: float = 6.0
    bootstrap_samples: int = 2000
    confidence_level: float = 0.95
    aggregation_freq: str = "30min"
    min_bucket_size: int = 5


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    tfidf: TfidfConfig = field(default_factory=TfidfConfig)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)


@dataclass(frozen=True, slots=True)
class VisualizationConfig:
    output_dir: str = "output/figures"
    max_points_scatter: int = 6000
    histogram_bins: int = 60
    time_bin: str = "15min"
    top_n: int = 20
    theme: str = "dark"
    export_html: bool = True
    export_png: bool = False


@dataclass(frozen=True, slots=True)
class LoggingConfig:
    level: str = "INFO"
    dir: str = "logs"
    console: bool = True
    json_file: bool = True
    max_bytes: int = 10 * 1024 * 1024
    backup_count: int = 5


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    output_dir: str = "output"
    report_subdir: str = "reports"
    fail_fast: bool = False

    @property
    def report_dir(self) -> Path:
        return Path(self.output_dir) / self.report_subdir


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Root of the configuration tree."""

    scraper: ScraperConfig = field(default_factory=ScraperConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


# --------------------------------------------------------------------------- #
# Construction helpers
# --------------------------------------------------------------------------- #
def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _coerce_scalar(raw: str) -> Any:
    """Interpret an environment string using YAML scalar rules.

    ``"true"`` becomes ``True``, ``"2000"`` becomes ``2000``, ``"[1, 2]"``
    becomes a list. Anything unparseable stays a string.
    """
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _env_overrides(environ: dict[str, str] | None = None) -> dict[str, Any]:
    """Translate ``MI__SECTION__KEY=value`` variables into a nested dict."""
    env = environ if environ is not None else dict(os.environ)
    overrides: dict[str, Any] = {}
    for name, value in env.items():
        if not name.startswith(ENV_PREFIX):
            continue
        path = [part.lower() for part in name[len(ENV_PREFIX) :].split(ENV_DELIMITER) if part]
        if not path:
            continue
        cursor = overrides
        for part in path[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):  # pragma: no cover - conflicting env keys
                raise ValueError(f"conflicting environment override at {name}")
        cursor[path[-1]] = _coerce_scalar(value)
    return overrides


def _build[T](cls: type[T], payload: dict[str, Any]) -> T:
    """Instantiate a (possibly nested) dataclass from a plain dict.

    Sequences are converted to tuples wherever the annotation asks for one,
    which is what keeps the frozen dataclasses genuinely hashable and safe to
    share across threads.
    """
    if not is_dataclass(cls):  # pragma: no cover - guarded by call sites
        raise TypeError(f"{cls!r} is not a dataclass")

    known = {f.name: f for f in fields(cls)}
    unknown = set(payload) - set(known)
    if unknown:
        raise TypeError(
            f"unknown configuration key(s) for {cls.__name__}: {', '.join(sorted(unknown))}"
        )

    kwargs: dict[str, Any] = {}
    for name, value in payload.items():
        annotation = known[name].type
        kwargs[name] = _convert(annotation, value)
    return cls(**kwargs)


def _convert(annotation: Any, value: Any) -> Any:
    """Convert one YAML value to match a dataclass field annotation."""
    # Annotations arrive as strings under `from __future__ import annotations`,
    # so resolve the few structural cases we care about by name.
    if isinstance(annotation, str):
        if annotation.startswith("tuple["):
            return tuple(value) if isinstance(value, list) else value
        resolved = _SECTION_TYPES.get(annotation)
        if resolved is not None and isinstance(value, dict):
            return _build(resolved, value)
        return value

    origin = get_origin(annotation)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    if is_dataclass(annotation) and isinstance(annotation, type) and isinstance(value, dict):
        return _build(annotation, value)
    if origin is not None and get_args(annotation) and isinstance(value, list):
        return tuple(value) if origin is tuple else value
    return value


_SECTION_TYPES: dict[str, type] = {
    "RateLimitConfig": RateLimitConfig,
    "RetryConfig": RetryConfig,
    "ScraperConfig": ScraperConfig,
    "PreprocessingConfig": PreprocessingConfig,
    "StorageConfig": StorageConfig,
    "TfidfConfig": TfidfConfig,
    "EmbeddingConfig": EmbeddingConfig,
    "SignalWeights": SignalWeights,
    "SignalConfig": SignalConfig,
    "AnalysisConfig": AnalysisConfig,
    "VisualizationConfig": VisualizationConfig,
    "LoggingConfig": LoggingConfig,
    "PipelineConfig": PipelineConfig,
}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"configuration root must be a mapping: {path}")
    return loaded


def load_config(
    override_path: Path | str | None = None,
    *,
    environ: dict[str, str] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Build the application config from all layers.

    Args:
        override_path: optional YAML file merged on top of the defaults.
        environ: environment mapping; defaults to :data:`os.environ`. Injectable
            so tests never have to mutate the real process environment.
        cli_overrides: nested dict merged last, used by ``main.py`` to apply
            flags such as ``--target 20000``.

    Returns:
        A fully validated, immutable :class:`AppConfig`.
    """
    payload = _read_yaml(DEFAULT_CONFIG_PATH)
    if override_path is not None:
        payload = _deep_merge(payload, _read_yaml(Path(override_path)))
    payload = _deep_merge(payload, _env_overrides(environ))
    if cli_overrides:
        payload = _deep_merge(payload, cli_overrides)
    return _build(AppConfig, payload)
