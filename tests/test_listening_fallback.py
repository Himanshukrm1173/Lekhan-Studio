"""Independent listening outages may yield a reviewable, measured transcript only."""
from types import SimpleNamespace

import pytest
from google.genai.errors import ClientError

from annotator.checkers import listening_checker as listening
from annotator.config import Settings
from annotator.llm import ProviderUnavailableError
from annotator.schema import BBox, SlideLayout, WordToken


def _run(monkeypatch, tmp_path, responses, words):
    def generate(*args, **kwargs):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)

    monkeypatch.setattr(listening, "generate_with_fallback", generate)
    monkeypatch.setattr(listening, "make_genai_client", lambda *a, **kw: None)
    monkeypatch.setattr(listening, "_make_compact_mp3", lambda path, work: path)
    monkeypatch.setattr(listening, "slice_audio_window", lambda src, start, end, dst, **kw: dst.write_bytes(b"clip"))
    media = tmp_path / "test.jpg"
    media.write_bytes(b"test input")
    box = BBox(x1=0, y1=0, x2=100, y2=100)
    layout = SlideLayout(width=100, height=100, diagram_zone=box, work_zone=box)
    return listening.listen_and_verify(
        media, media, layout, {"primary_text": "five", "words": words},
        3.0, tmp_path, Settings(_env_file=None, gemini_api_key="test"),
    )


_WORD = WordToken(id=5, text="five", start=1.25, end=1.65, source="sarvam")
_TRANSCRIPT = ('{"full_text":"5","segments":[{"id":0,"text":"5","start":1.25,"end":1.65,'
               '"word_start_id":5,"word_end_id":5}]}')


@pytest.mark.parametrize("responses", [
    [ClientError(429, {"error": {"message": "secret"}})] * 2,
    [_TRANSCRIPT, ProviderUnavailableError("secret")],
    [_TRANSCRIPT, '{"listening_score":0.8,"flagged_segment_ids":[0]}', ProviderUnavailableError("secret")],
    ["invalid JSON containing secret"],
])
def test_measured_fallback_never_passes_or_discloses_raw_errors(monkeypatch, tmp_path, responses):
    estimate = _WORD.model_copy(update={"id": 6, "source": "interpolated", "text": "guess"})
    transcript, result = _run(monkeypatch, tmp_path, iter(responses), [_WORD, estimate])
    assert transcript.words == [_WORD]
    assert transcript.full_text == "five"
    segment, = transcript.segments
    assert (segment.start, segment.end, segment.word_start_id, segment.word_end_id) == (1.25, 1.65, 5, 5)
    assert not result.passed and result.score == 0 and result.details["rebuilt_from_acoustic"]
    assert "secret" not in transcript.model_dump_json() + result.model_dump_json()


def test_no_measured_speech_preserves_failure(monkeypatch, tmp_path):
    with pytest.raises(ProviderUnavailableError):
        _run(monkeypatch, tmp_path, iter([ProviderUnavailableError("fail")] * 2),
             [_WORD.model_copy(update={"source": "interpolated"})])


def test_independently_checked_transcript_is_retained(monkeypatch, tmp_path):
    transcript, result = _run(monkeypatch, tmp_path, iter([_TRANSCRIPT, '{"listening_score":1.0}']), [_WORD])
    assert result.passed and transcript.full_text == "5"
    assert not result.details["rebuilt_from_acoustic"]


def test_cloud_read_timeout_recovers_without_repeating_the_prompt(monkeypatch, tmp_path):
    import httpx
    result, check = _run(monkeypatch, tmp_path, iter([httpx.ReadTimeout("response timeout")]), [_WORD])
    assert result.full_text == "five" and not check.passed
    assert check.details["independent_audio_verified"] is False


def test_gemini_default_httpx2_transport_preserves_speech(monkeypatch, tmp_path):
    import httpx2
    from unittest.mock import Mock

    client = SimpleNamespace(models=SimpleNamespace(generate_content=Mock(side_effect=httpx2.ReadTimeout("slow"))))
    monkeypatch.setattr(listening, "make_genai_client", lambda *a, **kw: client)
    monkeypatch.setattr(listening, "_make_compact_mp3", lambda path, work: path)
    media = tmp_path / "input.jpg"
    media.write_bytes(b"input")
    box = BBox(x1=0, y1=0, x2=100, y2=100)
    layout = SlideLayout(width=100, height=100, diagram_zone=box, work_zone=box)
    transcript, report = listening.listen_and_verify(
        media, media, layout, {"primary_text": "five", "words": [_WORD]},
        3.0, tmp_path, Settings(_env_file=None, gemini_api_key="test"),
    )
    client.models.generate_content.assert_called_once()
    assert transcript.words == [_WORD] and not report.passed
    assert report.details["independent_audio_verified"] is False
