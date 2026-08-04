"""Timeline scrolling and article harvesting.

The central difficulty is that X's timeline is **virtualized**: only ~15-25
article elements exist in the DOM at any moment, and cells are destroyed as
they leave the viewport. Two consequences drive the whole design:

1. **You must harvest as you scroll.** Scrolling to the bottom and then reading
   the DOM yields the last screen only. Every scroll step is therefore followed
   immediately by a harvest.

2. **Element handles go stale constantly.** A ``WebElement`` captured before a
   re-render raises ``StaleElementReferenceException`` on any subsequent
   access. Rather than retrying per element, this module extracts the article
   HTML for the entire viewport in **one** ``execute_script`` call. That is one
   round trip instead of N, and — critically — the DOM cannot change midway
   through a single synchronous script, so the whole batch is internally
   consistent. Per-element extraction of 20 articles costs ~20 WebDriver round
   trips at ~5-15 ms each; the bulk call costs one.

Scroll distance is a fraction of viewport height rather than a fixed pixel
count, so behaviour is identical across window sizes, and each step overlaps
the previous screen slightly to guarantee no cell is skipped between renders.
"""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from selenium.common.exceptions import (
    JavascriptException,
    StaleElementReferenceException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as ec
from selenium.webdriver.support.wait import WebDriverWait

from src.config.constants import ARTICLE_SELECTOR, THROTTLE_MARKERS
from src.config.settings import ScraperConfig
from src.utils.logging_config import get_logger, log_context

if TYPE_CHECKING:  # pragma: no cover - typing only
    from selenium.webdriver.chrome.webdriver import WebDriver

__all__ = ["ScrollHarvester", "ScrollOutcome", "HarvestBatch"]

logger = get_logger(__name__)

#: Collect the outer HTML of every article currently in the DOM in one call.
#: Returns an array of [tweetId, outerHTML] pairs so the caller can filter
#: already-seen IDs *before* paying the cost of transferring the markup.
_HARVEST_JS = """
const articles = document.querySelectorAll(arguments[0]);
const seen = new Set(arguments[1]);
const out = [];
for (const article of articles) {
  let id = null;
  const links = article.querySelectorAll('a[href*="/status/"]');
  for (const link of links) {
    const match = link.getAttribute('href').match(/\\/status\\/(\\d+)/);
    if (match) { id = match[1]; break; }
  }
  if (id === null || seen.has(id)) continue;
  out.push([id, article.outerHTML]);
}
return out;
"""

#: Page geometry in one round trip.
_GEOMETRY_JS = """
return [
  window.scrollY,
  window.innerHeight,
  document.documentElement.scrollHeight
];
"""

#: Scroll by a pixel delta using smooth behaviour where available. A single
#: jump to an absolute offset produces a scroll trace no human generates.
_SCROLL_JS = "window.scrollBy({top: arguments[0], left: 0, behavior: 'instant'});"


@dataclass(slots=True)
class HarvestBatch:
    """Articles collected from one viewport, plus the geometry that produced it."""

    fragments: list[str] = field(default_factory=list)
    tweet_ids: list[str] = field(default_factory=list)
    scroll_y: float = 0.0
    page_height: float = 0.0

    def __len__(self) -> int:
        return len(self.fragments)


@dataclass(slots=True)
class ScrollOutcome:
    """Result of one scroll-and-harvest step."""

    batch: HarvestBatch
    at_bottom: bool = False
    throttled: bool = False
    recovered_stale: bool = False


class ScrollHarvester:
    """Drives scrolling and per-viewport harvesting for a single driver."""

    def __init__(
        self,
        driver: WebDriver,
        config: ScraperConfig,
        *,
        rng: random.Random | None = None,
        sleep: Any = time.sleep,
    ) -> None:
        self._driver = driver
        self._config = config
        self._rng = rng or random.Random()
        self._sleep = sleep
        self._last_height = 0.0
        self._stagnant_height_count = 0

    # -- page state --------------------------------------------------------- #
    def wait_for_timeline(self, timeout: int | None = None) -> bool:
        """Block until at least one article renders.

        Returns ``False`` on timeout rather than raising: an empty timeline is
        an expected, recoverable state (throttling, a query with no recent
        results), and the caller decides whether to back off or rotate queries.
        """
        try:
            WebDriverWait(self._driver, timeout or self._config.element_timeout).until(
                ec.presence_of_element_located((By.CSS_SELECTOR, ARTICLE_SELECTOR))
            )
            return True
        except TimeoutException:
            logger.debug("no articles rendered within timeout")
            return False

    def detect_throttle(self) -> bool:
        """Heuristically detect a soft block.

        X does not return an HTTP status the driver can see — it renders an
        error card inside the timeline. Matching on the visible copy is the
        only signal available, so the check is deliberately narrow: it only
        looks at the page when *no* articles are present, which avoids
        misreading a tweet that happens to contain the words "try again later".
        """
        try:
            if self._driver.find_elements(By.CSS_SELECTOR, ARTICLE_SELECTOR):
                return False
            body = (self._driver.find_element(By.TAG_NAME, "body").text or "").lower()
        except WebDriverException:
            return False

        for marker in THROTTLE_MARKERS:
            if marker in body:
                logger.warning(
                    "throttle marker detected on page: %r", marker,
                    **log_context(marker=marker),
                )
                return True
        return False

    def geometry(self) -> tuple[float, float, float]:
        """Return ``(scroll_y, viewport_height, page_height)``."""
        try:
            values = self._driver.execute_script(_GEOMETRY_JS)
            return float(values[0]), float(values[1]), float(values[2])
        except (JavascriptException, WebDriverException, TypeError, IndexError):
            return 0.0, 0.0, 0.0

    # -- harvesting --------------------------------------------------------- #
    def harvest(
        self, seen_ids: set[str], recent_ids: Sequence[str] = ()
    ) -> HarvestBatch:
        """Extract every not-yet-seen article currently in the DOM.

        Filtering happens twice, at different scopes:

        * **In the browser**, against ``recent_ids`` — a bounded, genuinely
          recent window supplied by the caller. This skips serialising markup
          for cells that are already known, which is the dominant cost of the
          loop on a re-scrolled region. The full seen set is deliberately *not*
          shipped: at 20k IDs the payload would exceed the markup it saves, and
          a ``set`` has no order to take a recent slice from.
        * **In Python**, against the authoritative ``seen_ids``. This is what
          guarantees correctness; the browser-side pass is purely an
          optimisation and is allowed to be incomplete.

        Stale-element recovery: a re-render during extraction raises inside the
        script, and one retry is attempted after a short settle. A second
        failure returns an empty batch — the caller's scroll loop will
        naturally revisit the same region on the next step, so nothing is lost.
        """
        batch = HarvestBatch()
        scroll_y, _, page_height = self.geometry()
        batch.scroll_y = scroll_y
        batch.page_height = page_height

        window = list(recent_ids)[-_RECENT_ID_WINDOW:]
        for attempt in (1, 2):
            try:
                rows = self._driver.execute_script(_HARVEST_JS, ARTICLE_SELECTOR, window)
                break
            except StaleElementReferenceException:
                logger.debug("stale DOM during harvest (attempt %d)", attempt)
                if attempt == 2:
                    return batch
                self._sleep(0.4)
            except (JavascriptException, WebDriverException) as error:
                logger.warning("harvest script failed: %s", error)
                return batch
        else:  # pragma: no cover - loop always breaks or returns
            return batch

        if not rows:
            return batch

        for tweet_id, html in rows:
            if not tweet_id or tweet_id in seen_ids:
                continue
            batch.tweet_ids.append(str(tweet_id))
            batch.fragments.append(str(html))
        return batch

    # -- scrolling ---------------------------------------------------------- #
    def scroll_step(
        self, seen_ids: set[str], recent_ids: Sequence[str] = ()
    ) -> ScrollOutcome:
        """Advance one viewport and harvest what appears.

        Order is harvest-then-scroll: articles already on screen must be taken
        before the scroll destroys them.
        """
        batch = self.harvest(seen_ids, recent_ids)

        _, viewport, page_height = self.geometry()
        delta = max(int(viewport * self._config.scroll_step_ratio), 200)
        # Small random perturbation so the step size is not a constant.
        delta += self._rng.randint(-40, 40)

        try:
            self._driver.execute_script(_SCROLL_JS, delta)
        except (JavascriptException, WebDriverException) as error:
            logger.warning("scroll failed: %s", error)
            return ScrollOutcome(batch=batch, at_bottom=True)

        self._pause()

        new_y, new_viewport, new_height = self.geometry()
        at_bottom = self._detect_bottom(new_y, new_viewport, new_height)
        return ScrollOutcome(batch=batch, at_bottom=at_bottom)

    def _detect_bottom(self, scroll_y: float, viewport: float, page_height: float) -> bool:
        """Decide whether the timeline has stopped producing content.

        Two independent conditions, because either alone gives false positives:
        being visually at the bottom is normal while more content loads, and a
        static page height happens briefly during any fetch. Requiring the page
        height to stay unchanged across several consecutive steps *and* the
        viewport to be at the end is what makes the call reliable.
        """
        if page_height <= 0:
            return False

        if abs(page_height - self._last_height) < 1.0:
            self._stagnant_height_count += 1
        else:
            self._stagnant_height_count = 0
            self._last_height = page_height

        near_end = (scroll_y + viewport) >= (page_height - viewport * 0.5)
        return near_end and self._stagnant_height_count >= 3

    def _pause(self) -> None:
        """Sleep between scrolls.

        Beta-distributed rather than uniform: the resulting delays cluster
        toward the lower end with an occasional long pause, which matches how
        people actually read a timeline. A uniform distribution produces a flat
        histogram that is trivially distinguishable from human behaviour.
        """
        low, high = self._config.scroll_pause_range
        shaped = self._rng.betavariate(2.0, 5.0)
        self._sleep(low + shaped * (high - low))

    def jiggle(self) -> None:
        """Scroll up slightly and back down.

        Two purposes: it looks like a human re-reading something, and it forces
        X to re-render cells that were dropped, which recovers content that a
        long uninterrupted scroll can skip.
        """
        try:
            self._driver.execute_script(_SCROLL_JS, -self._rng.randint(150, 400))
            self._sleep(self._rng.uniform(0.3, 0.9))
        except (JavascriptException, WebDriverException):
            pass

    def reset(self) -> None:
        """Clear bottom-detection state; call after navigating to a new query."""
        self._last_height = 0.0
        self._stagnant_height_count = 0


#: How many recently-seen IDs to ship into the browser for pre-filtering. The
#: timeline holds ~25 articles, so a few hundred covers every cell that could
#: still be mounted, with generous headroom.
_RECENT_ID_WINDOW = 400
