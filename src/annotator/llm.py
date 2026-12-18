"""Gemini-first generation with an optional NVIDIA multimodal fallback."""

from __future__ import annotations

import base64
import json
import logging
import time
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import httpx
from httpcore import TimeoutException as CoreTimeout
try:
    from httpx2 import TransportError as SDKTransportError
    from httpcore2 import TimeoutException as SDKCoreTimeout
except ImportError:  # Older Gemini SDKs only install httpx.
    SDKTransportError = httpx.TransportError
    SDKCoreTimeout = CoreTimeout
from requests.exceptions import Timeout as RequestsTimeout
from pydantic import BaseModel, ValidationError

from annotator.config import get_settings
from google import genai
from google.genai import errors, types


DEFAULT_MODEL_CHAIN = ("gemini-3.8-flash",)


NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
LOG = logging.getLogger(__name__)


def _nvidia_parts(contents: Any) -> list[dict]:
    parts = []
    total_bytes = 0
    for item in contents if isinstance(contents, (list, tuple)) else [contents]:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, types.Part):
            raise ValueError("NVIDIA fallback requires inline media; Gemini file references are not transferable.")
        if item.text is not None:
            parts.append({"type": "text", "text": item.text})
            continue
        blob = item.inline_data
        if not blob or not blob.data:
            raise ValueError("NVIDIA fallback cannot transfer this media type.")
        mime = blob.mime_type or ""
        media_type = {
            "image/jpeg": "image_url", "image/png": "image_url", "image/webp": "image_url",
            "audio/wav": "audio_url", "audio/mpeg": "audio_url", "audio/mp3": "audio_url",
        }.get(mime)
        if not media_type:
            raise ValueError("NVIDIA fallback cannot transfer this media type.")
        total_bytes += len(blob.data)
        if total_bytes > 12 * 1024 * 1024:
            raise ValueError("NVIDIA fallback input exceeds the local 12 MiB media limit.")
        if mime == "audio/mp3":
            mime = "audio/mpeg"
        data_url = f"data:{mime};base64,{base64.b64encode(blob.data).decode('ascii')}"
        parts.append({"type": media_type, media_type: {"url": data_url}})
    return parts


class ProviderUnavailableError(RuntimeError):
    """A generation provider failed after fallback attempts."""


class IncompleteModelResponse(ValueError):
    """The provider returned a response that cannot be used by the next stage."""


def is_retryable_provider_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TransportError, ProviderUnavailableError, IncompleteModelResponse)):
        return True
    if not isinstance(exc, (errors.ClientError, errors.ServerError)):
        return False
    code = getattr(exc, "code", None)
    if code is not None:
        return code in (404, 429, 500, 502, 503, 504)
    return any(status in str(exc) for status in ("UNAVAILABLE", "NOT_FOUND", "DEADLINE_EXCEEDED"))


def _nvidia_generate(
    api_key: str, contents: Any, config: types.GenerateContentConfig,
    response_validator: Callable[[str], None] | None = None,
):
    schema = config.response_schema
    if config.tools or not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise ValueError("NVIDIA fallback supports structured calls without Gemini-only tools.")
    parts = _nvidia_parts(contents)
    json_schema = schema.model_json_schema()
    description = ("Return exactly one JSON object. Output all required fields. "
                   "Use null only for fields that allow it. No Markdown or reasoning text. JSON schema:\n"
                   + json.dumps(json_schema, ensure_ascii=False))
    structured = True
    correction = ""
    use_thinking = schema.__name__ == "BrainSolution"
    for attempt in range(2):
        payload = {
            "model": NVIDIA_MODEL,
            "messages": [{"role": "user", "content": [*parts, {"type": "text", "text": description + correction}]}],
            "temperature": config.temperature if config.temperature is not None else 0,
            "max_tokens": config.max_output_tokens or 12000,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": use_thinking},
        }
        if structured:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__.strip("_"), "schema": json_schema, "strict": False},
            }
        try:
            response = httpx.post(NVIDIA_URL, headers={"Authorization": f"Bearer {api_key}"},
                                  json=payload, timeout=httpx.Timeout(140, connect=10))
            if structured and attempt == 0 and response.status_code in (400, 422):
                structured = False
                continue
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                if attempt == 0 and use_thinking:
                    use_thinking = False
                    correction = ("\nKeep the answer compact. Include the actual worked derivation "
                                  "in steps; never return only the final answer.")
                    LOG.warning("NVIDIA %s output limit; trying one compact response.", schema.__name__)
                    continue
                raise ProviderUnavailableError(f"NVIDIA ran out of output space for {schema.__name__}.")
            body = choice["message"]["content"].strip()
            if body.startswith("```") and body.endswith("```") and "\n" in body:
                body = body.split("\n", 1)[1][:-3].strip()
            validated = schema.model_validate_json(body)
            if response_validator:
                response_validator(validated.model_dump_json())
        except IncompleteModelResponse as exc:
            if attempt:
                raise ProviderUnavailableError(f"NVIDIA {schema.__name__}: {exc}") from None
            use_thinking = False
            correction = ("\nPrior answer was incomplete. Provide an actual worked derivation "
                          "with concise intermediate steps, not just the final result.")
            continue
        except httpx.HTTPStatusError as exc:
            raise ProviderUnavailableError(f"NVIDIA returned HTTP {exc.response.status_code} during {schema.__name__}.") from None
        except httpx.TimeoutException:
            raise ProviderUnavailableError(f"NVIDIA timed out during {schema.__name__}.") from None
        except httpx.RequestError:
            raise ProviderUnavailableError(f"NVIDIA connection failed during {schema.__name__}.") from None
        except ValidationError as exc:
            # Do not log the prompt, credentials, raw output, or validation input.
            kinds = sorted({item["type"] for item in exc.errors(include_input=False, include_context=False)})
            LOG.warning("NVIDIA %s schema mismatch: %s", schema.__name__, ", ".join(kinds))
            correction = "\nYour prior output did not match the schema. Check required keys, exact enum values, and field types before returning JSON."
            continue
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            correction = "\nThe prior reply was missing or unreadable. Return a complete JSON object only."
            continue
        LOG.info("Used NVIDIA fallback for %s", schema.__name__)
        return SimpleNamespace(text=validated.model_dump_json())
    raise ProviderUnavailableError(f"NVIDIA did not return valid structured output for {schema.__name__}.") from None


def make_genai_client(api_key: str, timeout_ms: int = 35000, *, attempts: int = 2) -> genai.Client | None:
    """Create a Gemini client with bounded HTTP timeout and fast retry count."""
    if not api_key.strip():
        return None
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=attempts),
        ),
    )


def generate_with_fallback(
    client: genai.Client | None,
    primary_model: str,
    contents: Any,
    config: types.GenerateContentConfig,
    fallback_models: Sequence[str] = DEFAULT_MODEL_CHAIN,
    response_validator: Callable[[str], None] | None = None,
    *, prefer_measured: bool = False,
):
    """Use Gemini first and NVIDIA only after recoverable Gemini failures."""
    candidates: list[str] = []
    for m in [primary_model, *fallback_models]:
        if m and m not in candidates:
            candidates.append(m)

    last_exc: Exception | None = None
    nvidia_key = get_settings().nvidia_api_key.get_secret_value().strip()
    if client is None:
        if nvidia_key:
            return _nvidia_generate(nvidia_key, contents, config, response_validator)
        raise ValueError("Add GEMINI_API_KEY or NVIDIA_API_KEY to the local .env.")
    # A measured transcript can survive a listener outage. Avoid multiplying
    # the HTTP timeout across several models and then a second provider.
    if prefer_measured:
        candidates = candidates[:1]
        nvidia_key = ""
    sweeps = 1 if nvidia_key or prefer_measured else 2
    for sweep in range(sweeps):
        for model_id in candidates:
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=config,
                )
                schema = config.response_schema
                if response_validator:
                    response_validator(response.text or "")
                elif isinstance(schema, type) and issubclass(schema, BaseModel):
                    # A successful HTTP response may still contain a truncated
                    # or invalid plan. Detect it while fallback is still possible.
                    try:
                        schema.model_validate_json(response.text or "")
                    except ValidationError:
                        raise IncompleteModelResponse(
                            f"Gemini returned an invalid {schema.__name__} response."
                        ) from None
                LOG.info("Used Gemini model %s for %s", model_id,
                         getattr(config.response_schema, "__name__", "generation"))
                return response
            except (SDKTransportError, SDKCoreTimeout, CoreTimeout, RequestsTimeout, TimeoutError) as exc:
                # Different SDK transports expose different ReadTimeout classes.
                # Translate them at the provider boundary, without request data.
                last_exc = ProviderUnavailableError(f"Generation transport failed ({type(exc).__name__}).")
                continue
            except IncompleteModelResponse as exc:
                last_exc = exc
                continue
            except (errors.ClientError, errors.ServerError, httpx.TransportError) as exc:
                if is_retryable_provider_error(exc):
                    last_exc = exc
                    continue
                raise
        if sweep + 1 < sweeps:
            time.sleep(1.5)
    if last_exc is not None:
        if nvidia_key:
            return _nvidia_generate(nvidia_key, contents, config, response_validator)
        raise last_exc
    raise RuntimeError("No Gemini models configured.")
