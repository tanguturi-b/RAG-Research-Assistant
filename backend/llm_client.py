"""Dedicated HTTP client for Ollama chat completions."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class OllamaClientError(RuntimeError):
    """Base exception for Ollama client failures."""


class OllamaUnavailableError(OllamaClientError):
    """Raised when the Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama request times out."""


class OllamaHTTPError(OllamaClientError):
    """Raised when Ollama returns a non-success HTTP response."""


class OllamaResponseError(OllamaClientError):
    """Raised when Ollama returns malformed or invalid response data."""


class OllamaClient:
    """Client for Ollama's non-streaming /api/chat endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        timeout: float = 120,
        opener: Any | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-empty string.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise TypeError("timeout must be a positive number.")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._opener = opener or urllib.request

    def generate(
        self,
        prompt: str,
        *,
        response_format: str | dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string.")
        if not prompt.strip():
            raise ValueError("prompt must be non-empty.")

        merged_options: dict[str, Any] = {
            "temperature": 0.1,
            "seed": 42,
        }
        if isinstance(options, dict):
            merged_options.update(options)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": merged_options,
        }
        if response_format is not None:
            payload["format"] = response_format
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            if hasattr(self._opener, "urlopen"):
                response = self._opener.urlopen(
                    request,
                    timeout=self.timeout,
                )
            else:
                response = self._opener(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            raise OllamaHTTPError(
                f"Ollama returned HTTP status {exc.code}."
            ) from exc
        except TimeoutError as exc:
            raise OllamaTimeoutError(
                f"Ollama request timed out after {self.timeout} seconds."
            ) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError):
                raise OllamaTimeoutError(
                    f"Ollama request timed out after {self.timeout} seconds."
                ) from exc
            raise OllamaUnavailableError(
                f"Could not connect to Ollama: {reason}"
            ) from exc
        except (ConnectionError, OSError) as exc:
            raise OllamaUnavailableError(
                f"Could not connect to Ollama: {exc}"
            ) from exc

        try:
            status = getattr(response, "status", None)
            if status is None:
                status = getattr(response, "getcode", lambda: 200)()
            if status < 200 or status >= 300:
                raise OllamaHTTPError(
                    f"Ollama returned HTTP status {status}."
                )

            body = response.read()
            if isinstance(body, bytes):
                body = body.decode("utf-8")
            try:
                data = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise OllamaResponseError(
                    f"Ollama returned invalid JSON: {exc}"
                ) from exc
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()

        if not isinstance(data, dict):
            raise OllamaResponseError("Ollama response JSON must be an object.")

        message = data.get("message")
        if not isinstance(message, dict):
            raise OllamaResponseError(
                "Ollama response is missing the assistant message."
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaResponseError(
                "Ollama assistant message content must be a non-empty string."
            )

        return content
