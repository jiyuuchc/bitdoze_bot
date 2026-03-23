"""Tests for RobustWebsiteTools with fallback behavior."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from bitdoze_bot.website_tools import RobustWebsiteTools


class TestRobustWebsiteTools:
    """Tests for the RobustWebsiteTools class."""

    def test_read_url_basic_success(self) -> None:
        """Test successful read with basic WebsiteReader (no fallback)."""
        tool = RobustWebsiteTools()

        mock_docs = [MagicMock(to_dict=lambda: {"content": "Test content " * 100, "url": "https://example.com"})]

        with patch("agno.knowledge.reader.website_reader.WebsiteReader") as mock_reader_cls:
            mock_reader = MagicMock()
            mock_reader.read.return_value = mock_docs
            mock_reader_cls.return_value = mock_reader

            result = tool.read_url("https://example.com")

            # Should return content from basic reader
            assert "Test content" in result
            # Basic reader should be called
            mock_reader.read.assert_called_once()

    def test_read_url_fallback_on_403(self) -> None:
        """Test fallback to Jina on 403 Forbidden."""
        tool = RobustWebsiteTools()

        # Mock basic reader to raise 403
        mock_response = MagicMock()
        mock_response.status_code = 403

        with patch("agno.knowledge.reader.website_reader.WebsiteReader") as mock_reader_cls:
            mock_reader = MagicMock()
            mock_reader.read.side_effect = httpx.HTTPStatusError(
                "Forbidden", request=MagicMock(), response=mock_response
            )
            mock_reader_cls.return_value = mock_reader

            with patch.object(tool, "_read_jina", return_value="Jina content " * 50) as mock_jina:
                result = tool.read_url("https://example.com")

                # Should fallback to Jina
                mock_jina.assert_called_once_with("https://example.com")
                assert "Jina content" in result

    def test_read_url_fallback_on_429(self) -> None:
        """Test fallback to Jina on 429 Rate Limited."""
        tool = RobustWebsiteTools()

        mock_response = MagicMock()
        mock_response.status_code = 429

        with patch("agno.knowledge.reader.website_reader.WebsiteReader") as mock_reader_cls:
            mock_reader = MagicMock()
            mock_reader.read.side_effect = httpx.HTTPStatusError(
                "Rate limited", request=MagicMock(), response=mock_response
            )
            mock_reader_cls.return_value = mock_reader

            with patch.object(tool, "_read_jina", return_value="Jina content " * 50) as mock_jina:
                result = tool.read_url("https://example.com")

                mock_jina.assert_called_once()
                assert "Jina content" in result

    def test_read_url_fallback_on_503(self) -> None:
        """Test fallback to Jina on 503 Service Unavailable."""
        tool = RobustWebsiteTools()

        mock_response = MagicMock()
        mock_response.status_code = 503

        with patch("agno.knowledge.reader.website_reader.WebsiteReader") as mock_reader_cls:
            mock_reader = MagicMock()
            mock_reader.read.side_effect = httpx.HTTPStatusError(
                "Service unavailable", request=MagicMock(), response=mock_response
            )
            mock_reader_cls.return_value = mock_reader

            with patch.object(tool, "_read_jina", return_value="Jina content " * 50) as mock_jina:
                result = tool.read_url("https://example.com")

                mock_jina.assert_called_once()
                assert "Jina content" in result

    def test_read_url_fallback_on_blocked_content(self) -> None:
        """Test fallback to Jina when content contains bot detection indicators."""
        tool = RobustWebsiteTools()

        # Mock basic reader to return Cloudflare challenge page
        mock_docs = [
            MagicMock(
                to_dict=lambda: {"content": "Cloudflare is checking your browser. Please wait...", "url": "https://example.com"}
            )
        ]

        with patch("agno.knowledge.reader.website_reader.WebsiteReader") as mock_reader_cls:
            mock_reader = MagicMock()
            mock_reader.read.return_value = mock_docs
            mock_reader_cls.return_value = mock_reader

            with patch.object(tool, "_read_jina", return_value="Real content " * 50) as mock_jina:
                result = tool.read_url("https://example.com")

                # Should detect blocked content and fallback to Jina
                mock_jina.assert_called_once()
                assert "Real content" in result

    def test_read_url_other_http_errors_propagate(self) -> None:
        """Test that non-fallback HTTP errors (e.g., 404) propagate."""
        tool = RobustWebsiteTools()

        mock_response = MagicMock()
        mock_response.status_code = 404

        with patch("agno.knowledge.reader.website_reader.WebsiteReader") as mock_reader_cls:
            mock_reader = MagicMock()
            mock_reader.read.side_effect = httpx.HTTPStatusError(
                "Not found", request=MagicMock(), response=mock_response
            )
            mock_reader_cls.return_value = mock_reader

            with pytest.raises(httpx.HTTPStatusError):
                tool.read_url("https://example.com")

    def test_read_url_fallback_on_exception(self) -> None:
        """Test fallback to Jina on generic exceptions."""
        tool = RobustWebsiteTools()

        with patch("agno.knowledge.reader.website_reader.WebsiteReader") as mock_reader_cls:
            mock_reader = MagicMock()
            mock_reader.read.side_effect = Exception("Connection error")
            mock_reader_cls.return_value = mock_reader

            with patch.object(tool, "_read_jina", return_value="Jina content " * 50) as mock_jina:
                result = tool.read_url("https://example.com")

                mock_jina.assert_called_once()
                assert "Jina content" in result

    def test_is_valid_content_detects_blocked(self) -> None:
        """Test that blocked content indicators are detected."""
        tool = RobustWebsiteTools()

        assert not tool._is_valid_content("")
        assert not tool._is_valid_content("short")
        assert not tool._is_valid_content("cloudflare is checking your browser access")
        assert not tool._is_valid_content("Access Denied. Please verify you are human.")
        assert not tool._is_valid_content("Captcha required to continue")

        # Valid content
        assert tool._is_valid_content("This is a normal article about technology. " * 10)