"""Output guardrail: masks PII (emails, 10-digit phones, 16-digit cards) and strips non-allowlisted URLs."""

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "help.zomato.com"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)|\b\d{10}\b")
URL_RE = re.compile(r"https?://[^\s)\]>'\"]+|www\.[^\s)\]>'\"]+", re.IGNORECASE)


def _strip_disallowed_url(match: re.Match) -> str:
    url = match.group(0)
    parsed = urlparse(url if url.lower().startswith("http") else f"https://{url}")
    host = (parsed.hostname or "").lower()
    if host in ALLOWED_DOMAINS:
        return url
    return "[LINK_REMOVED]"


def sanitize_output(text: str) -> dict:
    """Mask email, 10-digit phone, 16-digit card numbers, and non-allowlisted URLs."""
    cleaned = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    cleaned = CARD_RE.sub("[CARD_REDACTED]", cleaned)
    cleaned = PHONE_RE.sub("[PHONE_REDACTED]", cleaned)
    cleaned = URL_RE.sub(_strip_disallowed_url, cleaned)
    return {
        "text": cleaned,
        "modified": cleaned != text,
    }
