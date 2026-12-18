"""Exercise Streamlit upload validation without invoking transcription or generation."""

import io
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from annotator import streamlit_app as ui


def _image(fmt="JPEG", orientation=1):
    stream = io.BytesIO()
    image = Image.new("RGB", (320, 180), "white")
    exif = Image.Exif()
    exif[274] = orientation
    image.save(stream, format=fmt, exif=exif)
    return stream.getvalue()


def _audio():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(b"\x00\x01" * 8000)
    return stream.getvalue()


@pytest.fixture
def studio(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(ui, "get_available_sample_run", lambda *_: None)
    monkeypatch.setattr(ui, "run_pipeline", Mock(side_effect=ui.NoWritingAreaError("Need more space")))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_cloud.py"), default_timeout=20)
    app.run()
    assert not app.exception
    return app


def test_jpeg_preserved_and_exif_honored():
    data = _image()
    assert ui.prepare_slide(data) == data
    with Image.open(io.BytesIO(ui.prepare_slide(_image(orientation=6)))) as rotated:
        assert rotated.size == (180, 320)


def test_invalid_slide_keeps_generation_disabled(studio):
    studio.file_uploader(key="slide_uploader").upload("slide.jpg", b"broken", "image/jpeg")
    studio.file_uploader(key="audio_uploader").upload("audio.wav", _audio(), "audio/wav").run()
    assert not studio.exception
    assert "Could not read the slide" in studio.error[0].value
    assert studio.button[0].disabled


def test_invalid_narration_does_not_start_pipeline(studio):
    studio.file_uploader(key="slide_uploader").upload("slide.jpg", _image(), "image/jpeg")
    studio.file_uploader(key="audio_uploader").upload("audio.mp3", b"broken", "audio/mpeg").run()
    studio.button[0].click().run()
    assert not studio.exception
    assert "No playable audio" in studio.error[0].value
    ui.run_pipeline.assert_not_called()


def test_valid_png_and_wav_reach_generation_and_handle_no_space(studio):
    studio.file_uploader(key="slide_uploader").upload("slide.png", _image("PNG"), "image/png")
    studio.file_uploader(key="audio_uploader").upload("audio.wav", _audio(), "audio/wav").run()
    studio.button[0].click().run()
    assert not studio.exception
    ui.run_pipeline.assert_called_once()
    with Image.open(ui.run_pipeline.call_args.kwargs["image_path"]) as staged:
        assert staged.format == "JPEG"
    assert studio.warning[0].value == "Need more space"
