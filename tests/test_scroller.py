"""Scroll and harvest logic, driven by a fake WebDriver.

The harvester deliberately talks to the browser through a very small surface —
``execute_script``, ``find_elements``, ``find_element`` — precisely so it can be
exercised without Chrome. These tests cover the parts that are easy to get
wrong and expensive to debug against a live site: bottom detection, stale-element
recovery, and the two-scope duplicate filtering.
"""

from __future__ import annotations

import random

import pytest
from selenium.common.exceptions import (
    JavascriptException,
    StaleElementReferenceException,
    WebDriverException,
)

from src.config.settings import ScraperConfig
from src.scraper.scroller import ScrollHarvester


class FakeElement:
    def __init__(self, text: str = "") -> None:
        self.text = text


class FakeDriver:
    """Minimal WebDriver stand-in.

    Models the two behaviours that matter: a virtualized timeline whose article
    set changes as you scroll, and a page height that stops growing at the end.
    """

    def __init__(
        self,
        *,
        pages: list[list[tuple[str, str]]] | None = None,
        page_height: float = 5000.0,
        viewport: float = 900.0,
        body_text: str = "",
        articles_present: bool = True,
    ) -> None:
        self.pages = pages or []
        self.page_index = 0
        self.scroll_y = 0.0
        self.viewport = viewport
        self.page_height = page_height
        self.body_text = body_text
        self.articles_present = articles_present
        self.raise_on_harvest: Exception | None = None
        self.harvest_calls = 0
        self.scroll_calls = 0
        self.last_seen_argument: list[str] | None = None

    def execute_script(self, script: str, *args):
        if "scrollHeight" in script:
            return [self.scroll_y, self.viewport, self.page_height]
        if "scrollBy" in script:
            self.scroll_calls += 1
            self.scroll_y = min(self.scroll_y + args[0], self.page_height)
            self.page_index = min(self.page_index + 1, len(self.pages))
            return None
        if "querySelectorAll" in script:
            self.harvest_calls += 1
            self.last_seen_argument = list(args[1]) if len(args) > 1 else []
            if self.raise_on_harvest is not None:
                error, self.raise_on_harvest = self.raise_on_harvest, None
                raise error
            if self.page_index >= len(self.pages):
                return []
            return [list(row) for row in self.pages[self.page_index]]
        return None

    def find_elements(self, by, value):
        return [FakeElement()] if self.articles_present else []

    def find_element(self, by, value):
        return FakeElement(self.body_text)


@pytest.fixture
def config() -> ScraperConfig:
    return ScraperConfig(scroll_pause_range=(0.0, 0.0), scroll_step_ratio=0.8)


def _harvester(driver: FakeDriver, config: ScraperConfig) -> ScrollHarvester:
    return ScrollHarvester(driver, config, rng=random.Random(42), sleep=lambda _: None)


class TestHarvest:
    def test_collects_articles_from_the_dom(self, config):
        driver = FakeDriver(pages=[[("111", "<article>a</article>"), ("222", "<article>b</article>")]])
        batch = _harvester(driver, config).harvest(set())

        assert batch.tweet_ids == ["111", "222"]
        assert len(batch.fragments) == 2

    def test_already_seen_ids_are_filtered_in_python(self, config):
        # The browser-side filter is only an optimisation; correctness lives here.
        driver = FakeDriver(pages=[[("111", "<a/>"), ("222", "<b/>")]])
        batch = _harvester(driver, config).harvest({"111"})
        assert batch.tweet_ids == ["222"]

    def test_recent_window_is_passed_to_the_browser(self, config):
        driver = FakeDriver(pages=[[("111", "<a/>")]])
        _harvester(driver, config).harvest({"999"}, ["777", "888"])
        # The full seen set must not be shipped; only the recent window.
        assert driver.last_seen_argument == ["777", "888"]

    def test_recent_window_is_capped(self, config):
        driver = FakeDriver(pages=[[("111", "<a/>")]])
        _harvester(driver, config).harvest(set(), [str(i) for i in range(5000)])
        assert len(driver.last_seen_argument) <= 400

    def test_stale_element_triggers_one_retry(self, config):
        driver = FakeDriver(pages=[[("111", "<a/>")]])
        driver.raise_on_harvest = StaleElementReferenceException("re-render")
        batch = _harvester(driver, config).harvest(set())

        assert driver.harvest_calls == 2  # failed once, retried once
        assert batch.tweet_ids == ["111"]

    def test_javascript_error_returns_an_empty_batch(self, config):
        driver = FakeDriver(pages=[[("111", "<a/>")]])
        driver.raise_on_harvest = JavascriptException("boom")
        batch = _harvester(driver, config).harvest(set())
        assert len(batch) == 0

    def test_webdriver_error_returns_an_empty_batch(self, config):
        driver = FakeDriver(pages=[[("111", "<a/>")]])
        driver.raise_on_harvest = WebDriverException("gone")
        assert len(_harvester(driver, config).harvest(set())) == 0

    def test_empty_dom_is_not_an_error(self, config):
        assert len(_harvester(FakeDriver(pages=[[]]), config).harvest(set())) == 0


class TestScrollStep:
    def test_harvests_before_scrolling(self, config):
        # Order matters: the timeline is virtualized, so scrolling first
        # destroys the cells that were on screen.
        driver = FakeDriver(pages=[[("111", "<a/>")], [("222", "<b/>")]])
        outcome = _harvester(driver, config).scroll_step(set())

        assert outcome.batch.tweet_ids == ["111"]
        assert driver.scroll_calls == 1

    def test_scroll_distance_scales_with_the_viewport(self, config):
        driver = FakeDriver(pages=[[]], viewport=1000.0)
        _harvester(driver, config).scroll_step(set())
        # ~0.8 * 1000 with a small random perturbation.
        assert 700 < driver.scroll_y < 900


class TestBottomDetection:
    def test_not_at_bottom_while_the_page_grows(self, config):
        driver = FakeDriver(pages=[[], [], []], page_height=5000.0)
        harvester = _harvester(driver, config)
        for _ in range(3):
            driver.page_height += 2000  # more content keeps loading
            assert harvester.scroll_step(set()).at_bottom is False

    def test_bottom_requires_a_stable_height_and_the_end_of_the_page(self, config):
        driver = FakeDriver(pages=[[]] * 10, page_height=2000.0, viewport=900.0)
        harvester = _harvester(driver, config)
        outcomes = [harvester.scroll_step(set()).at_bottom for _ in range(6)]
        # A single stagnant step is not enough; several in a row are.
        assert outcomes[0] is False
        assert outcomes[-1] is True

    def test_reset_clears_bottom_state(self, config):
        driver = FakeDriver(pages=[[]] * 10, page_height=2000.0, viewport=900.0)
        harvester = _harvester(driver, config)
        for _ in range(6):
            harvester.scroll_step(set())
        harvester.reset()
        driver.scroll_y = 0.0
        assert harvester.scroll_step(set()).at_bottom is False


class TestThrottleDetection:
    def test_marker_detected_when_no_articles_render(self, config):
        driver = FakeDriver(articles_present=False, body_text="Something went wrong, try again later")
        assert _harvester(driver, config).detect_throttle() is True

    def test_articles_present_means_no_throttle(self, config):
        # Guards the false positive: a tweet may itself say "try again later".
        driver = FakeDriver(articles_present=True, body_text="rate limit exceeded")
        assert _harvester(driver, config).detect_throttle() is False

    def test_clean_empty_page_is_not_a_throttle(self, config):
        driver = FakeDriver(articles_present=False, body_text="No results found")
        assert _harvester(driver, config).detect_throttle() is False

    def test_driver_error_is_not_reported_as_a_throttle(self, config):
        class BrokenDriver(FakeDriver):
            def find_elements(self, by, value):
                raise WebDriverException("driver died")

        assert _harvester(BrokenDriver(), config).detect_throttle() is False


class TestGeometry:
    def test_returns_the_page_geometry(self, config):
        driver = FakeDriver(page_height=4321.0, viewport=800.0)
        scroll_y, viewport, height = _harvester(driver, config).geometry()
        assert (scroll_y, viewport, height) == (0.0, 800.0, 4321.0)

    def test_degrades_to_zeros_on_error(self, config):
        class BrokenDriver(FakeDriver):
            def execute_script(self, script, *args):
                raise JavascriptException("no")

        assert _harvester(BrokenDriver(), config).geometry() == (0.0, 0.0, 0.0)
