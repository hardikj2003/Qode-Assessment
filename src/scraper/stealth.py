"""Browser fingerprint reduction.

Scope and intent: this reduces the *automation* signals that a stock Selenium
Chrome broadcasts, so that ordinary public-timeline reading is not blocked
purely for being scripted. It is not an evasion toolkit and makes no attempt to
defeat behavioural analysis or hide the client's identity — the session is a
normal logged-in browser and the traffic volume stays inside the politeness
budget the rate limiter enforces.

What actually gets checked, in rough order of how commonly it is used:

``navigator.webdriver``
    Set to ``true`` by ChromeDriver. The single most-tested flag. Chrome's
    ``--disable-blink-features=AutomationControlled`` switch handles it at the
    source, which is more robust than patching the property afterwards.

``window.chrome``
    Absent in headless builds; a real desktop Chrome always has it.

Permissions / plugins / languages
    Headless Chrome returns anomalous values for
    ``navigator.permissions.query({name:'notifications'})``, ships zero
    plugins, and reports an empty ``navigator.languages``.

WebGL vendor/renderer
    ``SwiftShader`` in headless mode versus real GPU strings on a desktop.

Scripts are installed with CDP's ``Page.addScriptToEvaluateOnNewDocument``,
which runs them before any page script on every document *including iframes* —
executing the same JS after ``driver.get()`` is too late, because detection code
typically runs in the document head.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Final

from src.utils.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover - typing only
    from selenium.webdriver.chrome.webdriver import WebDriver

__all__ = ["USER_AGENTS", "apply_stealth", "pick_user_agent", "viewport_jitter"]

logger = get_logger(__name__)

#: Recent desktop Chrome UAs. Kept plausible and current: a UA advertising a
#: Chrome version far from the driver's real one is itself a mismatch signal,
#: so these are refreshed alongside the pinned Selenium version.
USER_AGENTS: Final[tuple[str, ...]] = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36",
)

#: Executed before any page script on every new document.
_STEALTH_JS: Final[str] = """
(() => {
  // navigator.webdriver — belt and braces alongside the Chrome switch.
  try {
    Object.defineProperty(Navigator.prototype, 'webdriver', {
      get: () => undefined,
      configurable: true,
    });
  } catch (e) {}

  // window.chrome — present on every real desktop Chrome.
  if (!window.chrome) {
    window.chrome = {
      runtime: {},
      loadTimes: function () {},
      csi: function () {},
      app: { isInstalled: false },
    };
  }

  // Notification permission: headless reports 'denied' while the permission
  // state says 'prompt', a contradiction real browsers never produce.
  try {
    const originalQuery = window.navigator.permissions.query;
    window.navigator.permissions.query = (parameters) =>
      parameters.name === 'notifications'
        ? Promise.resolve({ state: Notification.permission })
        : originalQuery(parameters);
  } catch (e) {}

  // A desktop Chrome exposes a non-empty plugin list.
  try {
    Object.defineProperty(navigator, 'plugins', {
      get: () => [
        { name: 'PDF Viewer', filename: 'internal-pdf-viewer' },
        { name: 'Chrome PDF Viewer', filename: 'internal-pdf-viewer' },
        { name: 'Chromium PDF Viewer', filename: 'internal-pdf-viewer' },
      ],
      configurable: true,
    });
  } catch (e) {}

  try {
    Object.defineProperty(navigator, 'languages', {
      get: () => ['en-IN', 'en-GB', 'en-US', 'en'],
      configurable: true,
    });
  } catch (e) {}

  // WebGL vendor/renderer: headless answers SwiftShader.
  try {
    const getParameter = WebGLRenderingContext.prototype.getParameter;
    WebGLRenderingContext.prototype.getParameter = function (parameter) {
      if (parameter === 37445) return 'Intel Inc.';            // UNMASKED_VENDOR_WEBGL
      if (parameter === 37446) return 'Intel Iris OpenGL Engine'; // UNMASKED_RENDERER_WEBGL
      return getParameter.apply(this, arguments);
    };
  } catch (e) {}

  // Automation leaves these Chrome-internal properties behind.
  try {
    for (const key of Object.keys(window)) {
      if (key.startsWith('cdc_') || key.startsWith('$cdc_')) {
        delete window[key];
      }
    }
  } catch (e) {}

  // Hardware profile: 0 cores / 0 GB is a headless giveaway.
  try {
    Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 8 });
    Object.defineProperty(navigator, 'deviceMemory', { get: () => 8 });
  } catch (e) {}
})();
"""


def pick_user_agent(rng: random.Random | None = None) -> str:
    """Choose a user agent for this session.

    Chosen once per browser profile and then held constant: a UA that changes
    between requests inside one session is a far stronger anomaly than any
    single UA value.
    """
    generator = rng or random
    return generator.choice(USER_AGENTS)


def viewport_jitter(
    base: tuple[int, int], *, spread: int = 40, rng: random.Random | None = None
) -> tuple[int, int]:
    """Perturb the window size slightly.

    Identical viewport dimensions across sessions correlate them. A few dozen
    pixels of noise is enough to break that correlation without affecting the
    number of tweets rendered per screen.
    """
    generator = rng or random
    width, height = base
    return (
        max(1024, width + generator.randint(-spread, spread)),
        max(720, height + generator.randint(-spread, spread)),
    )


def apply_stealth(driver: WebDriver, *, timezone: str = "Asia/Kolkata") -> None:
    """Install the fingerprint patches on a live driver.

    Safe to call on any Chromium driver; every CDP call is individually guarded
    so that a Chrome build lacking one domain degrades rather than aborting the
    run.

    Args:
        driver: an already-started Chrome WebDriver.
        timezone: IANA zone reported to page scripts. Defaults to IST because a
            client reading Indian market content from a UTC clock is an obvious
            mismatch.
    """
    try:
        driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument", {"source": _STEALTH_JS}
        )
    except Exception as error:  # noqa: BLE001 - CDP availability varies by build
        logger.warning("could not install stealth script: %s", error)

    try:
        driver.execute_cdp_cmd("Emulation.setTimezoneOverride", {"timezoneId": timezone})
    except Exception as error:  # noqa: BLE001
        logger.debug("timezone override unavailable: %s", error)

    try:
        driver.execute_cdp_cmd(
            "Emulation.setLocaleOverride", {"locale": "en-IN"}
        )
    except Exception as error:  # noqa: BLE001
        logger.debug("locale override unavailable: %s", error)

    logger.debug("stealth patches applied (timezone=%s)", timezone)
