"""Robust website tools with automatic fallback to Jina.ai on failure."""

from __future__ import annotations

import json
import logging
from typing import List

import httpx
from agno.knowledge.document import Document
from agno.tools import Toolkit

logger = logging.getLogger(__name__)

# HTTP status codes that trigger fallback to Jina
_FALLBACK_STATUS_CODES = {403, 429, 503}

# Content indicators that suggest bot detection
_BLOCKED_INDICATORS = ["cloudflare", "access denied", "captcha", "robot check", "verify you are human"]


class RobustWebsiteTools(Toolkit):
    """Website tools with automatic fallback to Jina.ai on failure.

    Tries basic WebsiteReader first (fast, no external dependencies).
    If that fails with specific HTTP errors (403, 429, 503) or returns
    content that appears to be blocked, retries with Jina Reader.

    Jina.ai renders pages server-side, bypassing most bot detection.
    """

    def __init__(self) -> None:
        tools = [self.read_url]
        super().__init__(name="robust_website_tools", tools=tools)

    def read_url(self, url: str) -> str:
        """Read a URL and return the content.

        Args:
            url: The URL to read.

        Returns:
            The content of the URL as a string.
        """
        # Try basic first
        try:
            logger.debug("Attempting basic read for: %s", url)
            result = self._read_basic(url)
            if self._is_valid_content(result):
                logger.debug("Basic read successful for: %s", url)
                return result
            logger.debug("Basic read returned invalid content for: %s", url)
        except httpx.HTTPStatusError as e:
            if e.response.status_code in _FALLBACK_STATUS_CODES:
                logger.debug(
                    "Basic read failed with status %d for: %s, falling back to Jina",
                    e.response.status_code,
                    url,
                )
            else:
                raise  # Other HTTP errors should propagate
        except Exception as e:
            logger.debug("Basic read failed for %s: %s, falling back to Jina", url, e)

        # Fallback to Jina
        logger.info("Using Jina fallback for: %s", url)
        return self._read_jina(url)

    def _read_basic(self, url: str) -> str:
        """Use basic WebsiteReader (httpx + BeautifulSoup)."""
        from agno.knowledge.reader.website_reader import WebsiteReader

        reader = WebsiteReader(max_depth=1, max_links=1)
        docs: List[Document] = reader.read(url=url)
        return json.dumps([doc.to_dict() for doc in docs], indent=2)

    def _read_jina(self, url: str) -> str:
        """Use Jina Reader as fallback."""
        jina_url = f"https://r.jina.ai/{url}"
        response = httpx.get(jina_url, timeout=30, follow_redirects=True)
        response.raise_for_status()
        return response.text

    def _is_valid_content(self, content: str) -> bool:
        """Check if content appears to be valid (not blocked/empty).

        Args:
            content: The content to validate.

        Returns:
            True if content appears valid, False otherwise.
        """
        if not content:
            return False

        content_lower = content.lower()

        # Check for blocked indicators
        for indicator in _BLOCKED_INDICATORS:
            if indicator in content_lower:
                return False

        # Check for minimum content length (skip very short responses)
        # Ignore JSON structure and count actual content
        if len(content) < 200:
            return False

        return True