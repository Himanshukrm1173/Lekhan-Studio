"""Resilient Gemini API helper with fast timeout and automatic 404/503 model fallback."""

from __future__ import annotations

import time
from typing import Any, Sequence

from google import genai
from google.genai import errors, types


DEFAULT_MODEL_CHAIN = [
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
]


def make_genai_client(api_key: str, timeout_ms: int = 35000) -> genai.Client:
    """Create a Gemini client with bounded HTTP timeout and fast retry count."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=2),
        ),
    )


def generate_with_fallback(
    client: genai.Client,
    primary_model: str,
    contents: Any,
    config: types.GenerateContentConfig,
    fallback_models: Sequence[str] = DEFAULT_MODEL_CHAIN,
):
    """Call Gemini generate_content, falling back cleanly on 404/503/429/504 model errors."""
    candidates: list[str] = []
    for m in [primary_model, *fallback_models]:
        if m and m not in candidates:
            candidates.append(m)

    last_exc: Exception | None = None
    for sweep in range(2):
        for model_id in candidates:
            try:
                return client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=config,
                )
            except (errors.ClientError, errors.ServerError) as exc:
                code = getattr(exc, "code", None)
                msg = str(exc)
                if code in (404, 429, 500, 503, 504) or any(
                    k in msg for k in ("404", "503", "504", "UNAVAILABLE", "NOT_FOUND", "DEADLINE_EXCEEDED")
                ):
                    last_exc = exc
                    continue
                raise
        if sweep == 0:
            time.sleep(1.5)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Gemini models configured.")
