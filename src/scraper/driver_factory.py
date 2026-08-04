"""Chrome WebDriver construction.

Isolated from the scraper so that the collector holds a plain ``WebDriver`` and
can be driven by a fake in tests. Nothing here has logic worth unit-testing —
it is configuration — which is why it is excluded from the coverage target in
``pyproject.toml``.

The persistent profile is the important part. Pointing Chrome at a durable
``--user-data-dir`` means cookies, local storage and the login session survive
process restarts, so an interrupted run resumes without re-authenticating.
That matters both for politeness (each login is a fresh risk signal) and for
practicality (X challenges repeated logins with captcha).
"""

from __future__ import annotations

from pathlib import Path
from types import TracebackType

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.webdriver import WebDriver

from src.config.settings import ScraperConfig
from src.scraper.stealth import apply_stealth, pick_user_agent, viewport_jitter
from src.utils.logging_config import get_logger, log_context

__all__ = ["BrowserSession", "build_driver"]

logger = get_logger(__name__)

#: Switches that remove automation signals or reduce resource use. Grouped and
#: commented because an uncommented 20-line flag list is unmaintainable.
_BASE_ARGUMENTS: tuple[str, ...] = (
    # Removes the `navigator.webdriver` flag at the Blink level.
    "--disable-blink-features=AutomationControlled",
    # Suppresses the "Chrome is being controlled by automated software" bar.
    "--disable-infobars",
    # Required in containers; harmless on a desktop.
    "--no-sandbox",
    "--disable-dev-shm-usage",
    # Noise reduction: none of these are needed to read a timeline.
    "--disable-notifications",
    "--disable-popup-blocking",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--no-first-run",
    "--no-default-browser-check",
    "--password-store=basic",
    # X serves an India-localised experience for these.
    "--lang=en-IN",
)

#: Preferences applied to the profile. Blocking images cuts bandwidth by
#: roughly 70% on a media-heavy timeline, but is *off* by default: X lazily
#: renders cells and an image-free layout changes scroll heights, which
#: destabilises the harvest loop. Enable it only for text-only sweeps.
_PREFERENCES: dict[str, object] = {
    "profile.default_content_setting_values.notifications": 2,
    "profile.default_content_setting_values.geolocation": 2,
    "credentials_enable_service": False,
    "profile.password_manager_enabled": False,
    "intl.accept_languages": "en-IN,en-GB,en",
}


def _build_options(config: ScraperConfig, profile_dir: Path, *, block_images: bool) -> Options:
    options = Options()

    for argument in _BASE_ARGUMENTS:
        options.add_argument(argument)

    profile_dir.mkdir(parents=True, exist_ok=True)
    options.add_argument(f"--user-data-dir={profile_dir.resolve()}")
    options.add_argument("--profile-directory=Default")

    width, height = viewport_jitter(config.window_size)
    options.add_argument(f"--window-size={width},{height}")
    options.add_argument(f"--user-agent={pick_user_agent()}")

    if config.headless:
        # The "new" headless mode shares the rendering path with headful Chrome,
        # so it is dramatically less detectable than the legacy implementation.
        options.add_argument("--headless=new")
        options.add_argument("--disable-gpu")

    preferences = dict(_PREFERENCES)
    if block_images:
        preferences["profile.managed_default_content_settings.images"] = 2
    options.add_experimental_option("prefs", preferences)

    # Hides the `cdc_` automation switches from `window`.
    options.add_experimental_option("excludeSwitches", ["enable-automation", "enable-logging"])
    options.add_experimental_option("useAutomationExtension", False)

    return options


def build_driver(
    config: ScraperConfig,
    *,
    profile_dir: Path | None = None,
    block_images: bool = False,
    driver_path: str | None = None,
) -> WebDriver:
    """Start a Chrome WebDriver configured for this workload.

    Args:
        config: scraper settings (headless, window size, timeouts).
        profile_dir: persistent user-data directory; defaults to
            ``config.profile_dir``.
        block_images: skip image loading. Saves bandwidth, destabilises scroll
            height — see the note on :data:`_PREFERENCES`.
        driver_path: explicit chromedriver binary. Left unset, Selenium Manager
            resolves and caches a matching driver automatically.

    Returns:
        A started driver with stealth patches and timeouts applied.

    Raises:
        WebDriverException: if Chrome cannot be launched.
    """
    target_profile = profile_dir or Path(config.profile_dir)
    options = _build_options(config, target_profile, block_images=block_images)
    service = Service(executable_path=driver_path) if driver_path else Service()

    try:
        driver = webdriver.Chrome(options=options, service=service)
    except WebDriverException as error:
        logger.error(
            "failed to start Chrome: %s",
            error,
            **log_context(profile_dir=str(target_profile), headless=config.headless),
        )
        raise

    driver.set_page_load_timeout(config.page_load_timeout)
    driver.set_script_timeout(config.page_load_timeout)
    # No implicit wait: it interacts badly with explicit WebDriverWait and makes
    # every negative lookup pay the full timeout. All waits here are explicit.
    driver.implicitly_wait(0)

    apply_stealth(driver)

    logger.info(
        "chrome started (headless=%s, profile=%s)",
        config.headless,
        target_profile,
        **log_context(headless=config.headless, profile_dir=str(target_profile)),
    )
    return driver


class BrowserSession:
    """Context manager that guarantees the browser is closed.

    A leaked chromedriver holds the profile lock, so the *next* run fails with
    an opaque "user data directory is already in use" error. Wrapping the
    lifetime removes that failure mode entirely.
    """

    def __init__(
        self,
        config: ScraperConfig,
        *,
        profile_dir: Path | None = None,
        block_images: bool = False,
    ) -> None:
        self._config = config
        self._profile_dir = profile_dir
        self._block_images = block_images
        self.driver: WebDriver | None = None

    def __enter__(self) -> WebDriver:
        self.driver = build_driver(
            self._config, profile_dir=self._profile_dir, block_images=self._block_images
        )
        return self.driver

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.driver is None:
            return
        try:
            self.driver.quit()
            logger.info("chrome closed cleanly")
        except WebDriverException as error:  # pragma: no cover - teardown best effort
            logger.warning("error while closing chrome: %s", error)
        finally:
            self.driver = None
