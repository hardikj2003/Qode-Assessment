"""Authentication and session persistence.

X throttles logged-out search aggressively — an anonymous client typically gets
a few dozen results before the timeline degrades to an error state, which makes
the 2,000-tweet target unreachable without a session. Authentication here uses
only the normal web login form with the operator's own credentials; no API, no
token extraction, no paid service.

Session state is persisted twice, deliberately:

* the **Chrome profile directory** carries cookies, local storage and device
  trust, so a restart usually skips login entirely;
* a **cookie JSON snapshot** is the fallback for when the profile is lost or
  the run moves to another machine.

Credentials are read from the environment only. They are never written to disk,
never logged, and the login routine redacts them from exception messages.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from selenium.common.exceptions import (
    NoSuchElementException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as ec
from selenium.webdriver.support.wait import WebDriverWait

from src.config.constants import X_BASE_URL, X_HOME_URL, X_LOGIN_URL
from src.utils.logging_config import get_logger, log_context
from src.utils.retry import retry

if TYPE_CHECKING:  # pragma: no cover - typing only
    from selenium.webdriver.chrome.webdriver import WebDriver

__all__ = ["Credentials", "LoginError", "SessionManager"]

logger = get_logger(__name__)

#: Selectors for the multi-step login flow. X splits login across screens and
#: reuses generic autocomplete attributes, so each step is matched by the most
#: specific stable attribute available.
_USERNAME_INPUT = (By.CSS_SELECTOR, 'input[autocomplete="username"]')
_PASSWORD_INPUT = (By.CSS_SELECTOR, 'input[name="password"]')
_TOTP_INPUT = (By.CSS_SELECTOR, 'input[data-testid="ocfEnterTextTextInput"]')
_NEXT_BUTTON = (By.XPATH, '//button[.//span[text()="Next"]]')
_LOGIN_BUTTON = (By.CSS_SELECTOR, '[data-testid="LoginForm_Login_Button"]')
_SIDEBAR_ACCOUNT = (By.CSS_SELECTOR, '[data-testid="SideNav_AccountSwitcher_Button"]')
_PRIMARY_COLUMN = (By.CSS_SELECTOR, '[data-testid="primaryColumn"]')

#: Cookie whose presence indicates an authenticated session.
_AUTH_COOKIE = "auth_token"


class LoginError(RuntimeError):
    """Raised when authentication cannot be completed."""


@dataclass(frozen=True, slots=True)
class Credentials:
    """X login credentials sourced from the environment."""

    username: str
    password: str
    email: str | None = None
    totp_secret: str | None = None

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Credentials | None:
        """Read credentials from ``X_USERNAME`` / ``X_PASSWORD``.

        Returns ``None`` when either is missing, which the caller treats as
        "run anonymously" rather than as an error.
        """
        env = environ if environ is not None else dict(os.environ)
        username = (env.get("X_USERNAME") or "").strip()
        password = env.get("X_PASSWORD") or ""
        if not username or not password:
            return None
        return cls(
            username=username,
            password=password,
            email=(env.get("X_EMAIL") or "").strip() or None,
            totp_secret=(env.get("X_TOTP_SECRET") or "").strip() or None,
        )

    def __repr__(self) -> str:  # pragma: no cover - trivial
        """Redacted repr so credentials cannot leak via a traceback."""
        return f"Credentials(username={self.username!r}, password=<redacted>)"


def _generate_totp(secret: str, *, at_time: float | None = None) -> str:
    """Compute a 6-digit TOTP code (RFC 6238) from a base32 secret.

    Implemented inline rather than pulling in ``pyotp``: it is 15 lines of
    stdlib hmac, and the dependency footprint of this project is a deliverable
    in its own right.
    """
    import base64
    import hashlib
    import hmac
    import struct

    padded = secret.strip().replace(" ", "").upper()
    padded += "=" * (-len(padded) % 8)
    key = base64.b32decode(padded, casefold=True)
    counter = int((at_time if at_time is not None else time.time()) // 30)
    digest = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return f"{code % 1_000_000:06d}"


class SessionManager:
    """Owns login, session validation and cookie persistence for one driver."""

    def __init__(
        self,
        driver: WebDriver,
        *,
        cookie_path: Path,
        element_timeout: int = 20,
    ) -> None:
        self._driver = driver
        self._cookie_path = cookie_path
        self._timeout = element_timeout

    # -- state inspection --------------------------------------------------- #
    def is_authenticated(self) -> bool:
        """Check for a live session without navigating away from the page.

        The cookie check comes first because it is instant and does not touch
        the DOM; the sidebar probe is the confirmation that the cookie is not
        merely stale.
        """
        try:
            cookies = {cookie["name"] for cookie in self._driver.get_cookies()}
        except WebDriverException:
            return False
        if _AUTH_COOKIE not in cookies:
            return False

        try:
            self._driver.find_element(*_SIDEBAR_ACCOUNT)
        except (NoSuchElementException, WebDriverException):
            # The sidebar is absent on some routes even when logged in, so an
            # auth cookie plus a rendered timeline is accepted as sufficient.
            try:
                self._driver.find_element(*_PRIMARY_COLUMN)
            except (NoSuchElementException, WebDriverException):
                return False
        return True

    # -- cookie persistence ------------------------------------------------- #
    def save_cookies(self) -> None:
        """Snapshot cookies to disk with owner-only permissions."""
        try:
            cookies = self._driver.get_cookies()
        except WebDriverException as error:  # pragma: no cover - driver dependent
            logger.warning("could not read cookies: %s", error)
            return

        self._cookie_path.parent.mkdir(parents=True, exist_ok=True)
        self._cookie_path.write_text(json.dumps(cookies, indent=2), encoding="utf-8")
        # Session cookies are credential-equivalent; 0600 keeps them off other
        # accounts on a shared host.
        self._cookie_path.chmod(0o600)
        logger.info(
            "saved %d cookies", len(cookies), **log_context(cookie_count=len(cookies))
        )

    def load_cookies(self) -> bool:
        """Restore a cookie snapshot. Returns ``True`` if any were applied.

        The driver must already be on an x.com page: Chrome refuses cookies for
        a domain other than the current one.
        """
        if not self._cookie_path.exists():
            return False

        try:
            cookies: list[dict[str, Any]] = json.loads(
                self._cookie_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            logger.warning("cookie snapshot unreadable: %s", error)
            return False

        if X_BASE_URL not in (self._driver.current_url or ""):
            self._driver.get(X_BASE_URL)

        applied = 0
        for cookie in cookies:
            # Selenium rejects these keys; sameSite values vary by Chrome build.
            payload = {k: v for k, v in cookie.items() if k not in {"sameSite", "expiry"}}
            if "expiry" in cookie and isinstance(cookie["expiry"], int):
                payload["expiry"] = cookie["expiry"]
            try:
                self._driver.add_cookie(payload)
                applied += 1
            except WebDriverException:
                continue

        logger.info(
            "restored %d/%d cookies", applied, len(cookies),
            **log_context(applied=applied, total=len(cookies)),
        )
        return applied > 0

    # -- login -------------------------------------------------------------- #
    def ensure_session(self, credentials: Credentials | None) -> bool:
        """Bring the driver to an authenticated state if at all possible.

        Order of attempts, cheapest first:

        1. the persistent profile may already hold a live session;
        2. a saved cookie snapshot;
        3. a full form login, if credentials were supplied.

        Returns:
            ``True`` when authenticated. ``False`` means the caller should
            proceed anonymously — degraded, not fatal.
        """
        self._driver.get(X_HOME_URL)
        if self.is_authenticated():
            logger.info("existing browser profile session is valid")
            return True

        if self.load_cookies():
            self._driver.get(X_HOME_URL)
            if self.is_authenticated():
                logger.info("session restored from cookie snapshot")
                return True
            logger.info("cookie snapshot was stale")

        if credentials is None:
            logger.warning(
                "no credentials supplied; continuing anonymously. X restricts "
                "logged-out search heavily, so expect materially lower yield."
            )
            return False

        try:
            self._login(credentials)
        except (LoginError, TimeoutException, WebDriverException) as error:
            # Never interpolate the exception into a message that might contain
            # a typed password; Selenium includes page source in some errors.
            logger.error(
                "login failed (%s); continuing anonymously", type(error).__name__,
                **log_context(error_type=type(error).__name__),
            )
            return False

        self.save_cookies()
        return True

    def wait_for_manual_login(
        self,
        *,
        timeout_seconds: int = 300,
        poll_seconds: float = 2.0,
        on_wait: Callable[[int], None] | None = None,
    ) -> bool:
        """Open the login page and wait for a human to complete it.

        This exists because automated login is the least reliable part of the
        whole system, and not because of anything the code does wrong: X
        routinely interposes a captcha, an "unusual activity" interstitial, an
        email/phone identity challenge or an app-based 2FA prompt. Those are
        designed to be unsolvable by a script, and attempting them repeatedly
        is the fastest way to get an account locked.

        Logging in by hand once is the correct answer. The session then lives in
        the persistent Chrome profile and the cookie snapshot, so this is a
        one-time cost rather than a per-run one.

        Args:
            timeout_seconds: how long to wait for the human.
            poll_seconds: interval between authentication checks.
            on_wait: called with elapsed seconds on each poll, for progress
                reporting from the CLI.

        Returns:
            ``True`` if a session was established before the timeout.
        """
        self._driver.get(X_HOME_URL)
        if self.is_authenticated():
            logger.info("already authenticated; no manual login needed")
            return True

        self._driver.get(X_LOGIN_URL)
        logger.info(
            "waiting up to %ds for manual login in the open browser window",
            timeout_seconds,
        )

        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if self.is_authenticated():
                self.save_cookies()
                logger.info("manual login detected; session saved")
                return True
            if on_wait is not None:
                on_wait(int(timeout_seconds - (deadline - time.monotonic())))
            time.sleep(poll_seconds)

        logger.warning("manual login timed out after %ds", timeout_seconds)
        return False

    @retry(
        (TimeoutException, WebDriverException),
        max_attempts=2,
        base_delay=5.0,
        give_up_on=(LoginError,),
    )
    def _login(self, credentials: Credentials) -> None:
        """Drive the multi-step login form.

        Retried once: the first attempt occasionally races X's client-side
        router. A :class:`LoginError` (bad credentials, unsupported challenge)
        is not retried — repeating it only accelerates an account lock.
        """
        driver = self._driver
        wait = WebDriverWait(driver, self._timeout)

        logger.info("starting login flow for @%s", credentials.username)
        driver.get(X_LOGIN_URL)

        username_field = wait.until(ec.element_to_be_clickable(_USERNAME_INPUT))
        username_field.clear()
        username_field.send_keys(credentials.username)
        wait.until(ec.element_to_be_clickable(_NEXT_BUTTON)).click()

        # X may interject an identity challenge asking for the email or phone
        # associated with the account.
        try:
            challenge = WebDriverWait(driver, 5).until(
                ec.presence_of_element_located(_TOTP_INPUT)
            )
            if credentials.email is None:
                raise LoginError("identity challenge raised but X_EMAIL is not set")
            challenge.send_keys(credentials.email)
            wait.until(ec.element_to_be_clickable(_NEXT_BUTTON)).click()
            logger.info("answered identity challenge with configured email")
        except TimeoutException:
            pass  # no challenge; the common path

        password_field = wait.until(ec.element_to_be_clickable(_PASSWORD_INPUT))
        password_field.send_keys(credentials.password)
        wait.until(ec.element_to_be_clickable(_LOGIN_BUTTON)).click()

        # Two-factor step, if the account has TOTP enabled.
        try:
            totp_field = WebDriverWait(driver, 6).until(
                ec.presence_of_element_located(_TOTP_INPUT)
            )
            if not credentials.totp_secret:
                raise LoginError("2FA prompt raised but X_TOTP_SECRET is not set")
            totp_field.send_keys(_generate_totp(credentials.totp_secret))
            wait.until(ec.element_to_be_clickable(_NEXT_BUTTON)).click()
            logger.info("submitted TOTP code")
        except TimeoutException:
            pass

        wait.until(ec.presence_of_element_located(_PRIMARY_COLUMN))
        if not self.is_authenticated():
            raise LoginError("login flow completed but no auth cookie was set")

        logger.info(
            "authenticated as @%s", credentials.username,
            **log_context(username=credentials.username),
        )
