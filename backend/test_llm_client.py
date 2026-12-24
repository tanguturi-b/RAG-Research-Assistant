import json
import urllib.error

import pytest

from backend.llm_client import (
    OllamaClient,
    OllamaHTTPError,
    OllamaResponseError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)


class FakeResponse:

    def __init__(self, body, status=200):
        self.body = body
        self.status = status
        self.closed = False

    def read(self):
        if isinstance(self.body, bytes):
            return self.body
        return self.body.encode("utf-8")

    def close(self):
        self.closed = True


class FakeOpener:

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def urlopen(self, request, timeout):
        self.calls.append((request, timeout))
        if self.error is not None:
            raise self.error
        return self.response


def test_successful_generation_and_request_payload():
    opener = FakeOpener(
        FakeResponse(
            json.dumps({
                "message": {
                    "role": "assistant",
                    "content": "Dense passage retrieval.",
                }
            })
        )
    )
    client = OllamaClient(opener=opener)

    answer = client.generate("What is DPR?")

    assert answer == "Dense passage retrieval."
    request, timeout = opener.calls[0]
    payload = json.loads(request.data.decode("utf-8"))
    assert request.full_url == "http://localhost:11434/api/chat"
    assert timeout == 120
    assert payload == {
        "model": "qwen2.5:3b",
        "messages": [{"role": "user", "content": "What is DPR?"}],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "seed": 42,
        },
    }


def test_connection_failure():
    opener = FakeOpener(error=urllib.error.URLError("connection refused"))

    with pytest.raises(OllamaUnavailableError, match="Could not connect"):
        OllamaClient(opener=opener).generate("Hello")


def test_timeout():
    opener = FakeOpener(error=TimeoutError())

    with pytest.raises(OllamaTimeoutError, match="timed out"):
        OllamaClient(opener=opener).generate("Hello")


def test_urllib_timeout_reason():
    opener = FakeOpener(
        error=urllib.error.URLError(TimeoutError())
    )

    with pytest.raises(OllamaTimeoutError, match="timed out"):
        OllamaClient(opener=opener).generate("Hello")


def test_http_error():
    opener = FakeOpener(FakeResponse("error", status=503))

    with pytest.raises(OllamaHTTPError, match="503"):
        OllamaClient(opener=opener).generate("Hello")


def test_url_http_error():
    opener = FakeOpener(
        error=urllib.error.HTTPError(
            "http://localhost:11434/api/chat",
            503,
            "Service unavailable",
            {},
            None,
        )
    )

    with pytest.raises(OllamaHTTPError, match="503"):
        OllamaClient(opener=opener).generate("Hello")


def test_malformed_json():
    opener = FakeOpener(FakeResponse("{not-json"))

    with pytest.raises(OllamaResponseError, match="invalid JSON"):
        OllamaClient(opener=opener).generate("Hello")


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": None},
        {"message": {}},
        {"message": {"content": None}},
        {"message": {"content": ""}},
        {"message": {"content": "   "}},
    ],
)
def test_missing_or_invalid_response_content(body):
    opener = FakeOpener(FakeResponse(json.dumps(body)))

    with pytest.raises(OllamaResponseError):
        OllamaClient(opener=opener).generate("Hello")


def test_custom_model_and_timeout():
    opener = FakeOpener(
        FakeResponse(
            json.dumps({"message": {"content": "Answer"}})
        )
    )
    client = OllamaClient(
        base_url="http://127.0.0.1:1234/",
        model="custom",
        timeout=30,
        opener=opener,
    )

    assert client.generate("Hello") == "Answer"
    request, timeout = opener.calls[0]
    payload = json.loads(request.data.decode("utf-8"))
    assert request.full_url == "http://127.0.0.1:1234/api/chat"
    assert timeout == 30
    assert payload["model"] == "custom"
