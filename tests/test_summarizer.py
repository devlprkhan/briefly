import httpx
import pytest
from pydantic import ValidationError

from briefly import summarizer
from briefly.summarizer import Summary


# 1. Valid JSON returns a Summary
def test_valid_json(monkeypatch):
    fake_json = (
        '{"headline": "Rain in Lahore", '
        '"summary": "Heavy rain cooled down Lahore today.", '
        '"topics": ["weather", "Lahore"]}'
    )
    monkeypatch.setattr(summarizer, "call_llm", lambda text: fake_json)

    result = summarizer.summarize("Rain fell in Lahore.")

    assert isinstance(result, Summary)
    assert result.headline == "Rain in Lahore"
    assert result.summary == "Heavy rain cooled down Lahore today."
    assert result.topics == ["weather", "Lahore"]


# 2. Malformed JSON raises ValidationError
def test_malformed_json_raises(monkeypatch):
    monkeypatch.setattr(summarizer, "call_llm", lambda text: "not valid json")

    with pytest.raises(ValidationError):
        summarizer.summarize("Rain fell in Lahore.")


# 3. Missing required field raises ValidationError
def test_missing_field_raises(monkeypatch):
    # Missing "topics"
    incomplete_json = '{"headline": "Rain in Lahore", "summary": "Heavy rain cooled down Lahore today."}'
    monkeypatch.setattr(summarizer, "call_llm", lambda text: incomplete_json)

    with pytest.raises(ValidationError):
        summarizer.summarize("Rain fell in Lahore.")


# 4. Markdown-fenced JSON works (tests clean_json)
def test_fenced_json(monkeypatch):
    fenced_json = (
        "```json\n"
        '{"headline": "Rain in Lahore", '
        '"summary": "Heavy rain cooled down Lahore today.", '
        '"topics": ["weather", "Lahore"]}\n'
        "```"
    )
    monkeypatch.setattr(summarizer, "call_llm", lambda text: fenced_json)

    result = summarizer.summarize("Rain fell in Lahore.")

    assert isinstance(result, Summary)
    assert result.headline == "Rain in Lahore"
    assert result.summary == "Heavy rain cooled down Lahore today."
    assert result.topics == ["weather", "Lahore"]


# 5. JSON with conversational text before/after works (tests hardened clean_json)
def test_json_with_preamble(monkeypatch):
    noisy_output = (
        "Sure! Here is the JSON summary you requested:\n"
        '{"headline": "Rain in Lahore", '
        '"summary": "It rained.", '
        '"topics": ["weather"]}\n'
        "Let me know if you need anything else!"
    )
    monkeypatch.setattr(summarizer, "call_llm", lambda text: noisy_output)

    result = summarizer.summarize("Rain fell in Lahore.")

    assert isinstance(result, Summary)
    assert result.topics == ["weather"]


# 6. Retry succeeds on 429 and 5xx errors
def test_call_llm_retries_on_429_and_5xx(monkeypatch):
    monkeypatch.setattr(summarizer, "API_KEY", "test-key")
    sleep_calls = []
    monkeypatch.setattr(summarizer.time, "sleep", lambda s: sleep_calls.append(s))

    req = httpx.Request("POST", "https://openrouter.ai")
    responses = [
        httpx.Response(429, text="Rate limited", request=req),
        httpx.Response(503, text="Service unavailable", request=req),
        httpx.Response(
            200,
            json={"choices": [{"message": {"content": "final success"}}]},
            request=req,
        ),
    ]
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: responses.pop(0))

    result = summarizer.call_llm("Hello")

    assert result == "final success"
    assert sleep_calls == [1, 2]
    assert len(responses) == 0


# 7. Non-retryable 400 fails immediately without sleeping
def test_call_llm_no_retry_on_400(monkeypatch):
    monkeypatch.setattr(summarizer, "API_KEY", "test-key")
    sleep_calls = []
    monkeypatch.setattr(summarizer.time, "sleep", lambda s: sleep_calls.append(s))

    req = httpx.Request("POST", "https://openrouter.ai")
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: httpx.Response(400, text="Bad request", request=req),
    )

    with pytest.raises(RuntimeError, match="API error: 400"):
        summarizer.call_llm("Hello")

    assert sleep_calls == []


# 8. Real API integration test (skipped when running -m "not integration")
@pytest.mark.integration
def test_real_api_integration():
    result = summarizer.summarize("Rain fell in Lahore.")

    assert isinstance(result, Summary)
    assert len(result.headline) > 0
    assert len(result.topics) > 0
