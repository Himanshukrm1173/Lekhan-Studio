"""Exercise model selection with simulated provider replies and no credentials."""
from types import SimpleNamespace
from unittest.mock import Mock

import httpcore
import httpcore2
import httpx2
import httpx
import requests
import pytest
from google.genai import types
from google.genai.errors import ClientError

from annotator import llm
from annotator.config import Settings
from annotator.schema import AnnotationPlan


_CONFIG = types.GenerateContentConfig(response_schema=AnnotationPlan, response_mime_type="application/json")
_VALID = '{"total_duration":2.5,"events":[]}'


def _setup(monkeypatch, replies, nvidia_key=""):
    settings = Settings(_env_file=None, nvidia_api_key=nvidia_key)
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    return SimpleNamespace(models=SimpleNamespace(generate_content=Mock(side_effect=replies)))


@pytest.mark.parametrize("text", [None, '{"total_duration":', '{"events":"secret"}'])
def test_bad_response_tries_next_gemini_model(monkeypatch, text):
    replies = [SimpleNamespace(text=text), SimpleNamespace(text=_VALID)]
    client = _setup(monkeypatch, replies)
    response = llm.generate_with_fallback(client, "one", ["prompt"], _CONFIG, ("two",))
    assert response.text == _VALID
    assert [c.kwargs["model"] for c in client.models.generate_content.call_args_list] == ["one", "two"]


def test_exhausted_malformed_replies_are_retryable_and_private(monkeypatch):
    client = _setup(monkeypatch, [SimpleNamespace(text="private response")] * 2)
    with pytest.raises(llm.IncompleteModelResponse) as caught:
        llm.generate_with_fallback(client, "one", ["prompt"], _CONFIG, ())
    assert llm.is_retryable_provider_error(caught.value)
    assert "private response" not in str(caught.value)


@pytest.mark.parametrize("failure", [
    SimpleNamespace(text='{"total_duration":"incomplete"}'),
    ClientError(429, {"error": {"message": "quota"}}),
])
def test_nvidia_receives_retry_after_gemini_exhaustion(monkeypatch, failure):
    client = _setup(monkeypatch, [failure], nvidia_key="example")
    post = Mock(return_value=httpx.Response(
        200, request=httpx.Request("POST", llm.NVIDIA_URL),
        json={"choices": [{"message": {"content": _VALID}}]},
    ))
    monkeypatch.setattr(llm.httpx, "post", post)
    result = llm.generate_with_fallback(client, "one", ["prompt"], _CONFIG, ())
    assert AnnotationPlan.model_validate_json(result.text).total_duration == 2.5
    post.assert_called_once()


def test_nvidia_rate_limit_propagates_as_retryable_error(monkeypatch):
    client = _setup(monkeypatch, [SimpleNamespace(text="")], nvidia_key="example")
    monkeypatch.setattr(llm.httpx, "post", Mock(return_value=httpx.Response(
        429, request=httpx.Request("POST", llm.NVIDIA_URL),
    )))
    with pytest.raises(llm.ProviderUnavailableError) as caught:
        llm.generate_with_fallback(client, "one", ["prompt"], _CONFIG, ())
    assert llm.is_retryable_provider_error(caught.value)


def test_measured_audio_avoids_repeating_a_timed_out_listener(monkeypatch):
    client = _setup(monkeypatch, [httpx.ReadTimeout("time limit")], nvidia_key="example")
    backup = Mock()
    monkeypatch.setattr(llm, "_nvidia_generate", backup)
    with pytest.raises(httpx.ReadTimeout):
        llm.generate_with_fallback(client, "one", ["prompt"], _CONFIG, ("two",), prefer_measured=True)
    client.models.generate_content.assert_called_once()
    backup.assert_not_called()


@pytest.mark.parametrize("timeout", [
    pytest.param(httpcore.ReadTimeout, id="httpcore"),
    pytest.param(httpcore2.ReadTimeout, id="httpcore2"),
    pytest.param(httpx2.ReadTimeout, id="httpx2"),
    pytest.param(requests.exceptions.ReadTimeout, id="requests"),
])
def test_sdk_transport_timeout_converted_to_provider_failure(monkeypatch, timeout):
    client = _setup(monkeypatch, [timeout("raw request text")])
    with pytest.raises(llm.ProviderUnavailableError) as error:
        llm.generate_with_fallback(client, "one", ["prompt"], _CONFIG, prefer_measured=True)
    assert "raw request text" not in str(error.value)
