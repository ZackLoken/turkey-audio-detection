"""Sanity check for the axis-free canvas spectrogram render."""

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _make_wav(path: Path, duration_s: float = 3.0, sr: int = 48000) -> None:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    # Mix of three tones so the mel spectrogram has actual content in the
    # canvas band.
    data = (
        0.2 * np.sin(2 * np.pi * 400 * t)
        + 0.2 * np.sin(2 * np.pi * 1200 * t)
        + 0.2 * np.sin(2 * np.pi * 3500 * t)
    ).astype("float32")
    sf.write(str(path), data, sr)


def test_spectrogram_for_canvas_returns_exact_dimensions(
    tmp_path: Path,
) -> None:
    pytest.importorskip("PIL")
    from turkey_audio_detection.app import (
        CANVAS_HEIGHT,
        CANVAS_WIDTH,
        _spectrogram_for_canvas,
    )

    wav = tmp_path / "test.wav"
    _make_wav(wav)

    img = _spectrogram_for_canvas(str(wav), CANVAS_WIDTH, CANVAS_HEIGHT)
    assert img is not None
    assert img.size == (CANVAS_WIDTH, CANVAS_HEIGHT)
    assert img.mode == "RGB"


def test_spectrogram_for_canvas_returns_none_for_missing_file(
    tmp_path: Path,
) -> None:
    from turkey_audio_detection.app import (
        CANVAS_HEIGHT,
        CANVAS_WIDTH,
        _spectrogram_for_canvas,
    )

    img = _spectrogram_for_canvas(
        str(tmp_path / "does_not_exist.wav"), CANVAS_WIDTH, CANVAS_HEIGHT
    )
    assert img is None


def test_cache_stage_counts_and_logs_a_clip_it_cannot_read(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from turkey_audio_detection.layout import RunLayout
    from turkey_audio_detection.stages import stage_cache_spectrograms

    layout = RunLayout.from_project_root(tmp_path, "run_20260424T010101Z")
    layout.ensure_dirs()
    damaged = layout.clips_dir / "damaged.wav"
    damaged.write_bytes(b"not audio")
    not_finite = layout.clips_dir / "not_finite.wav"
    samples = np.full(3000, np.nan, dtype="float32")
    sf.write(str(not_finite), samples, 16000, subtype="FLOAT")
    _make_wav(layout.clips_dir / "good.wav")
    (layout.queue_dir / "review_queue.csv").write_text(
        "item_id,clip_path\n"
        "damaged,clips/damaged.wav\n"
        "not_finite,clips/not_finite.wav\n"
        "good,clips/good.wav\n"
    )

    summary = stage_cache_spectrograms(layout)

    assert summary == {"total": 3, "rendered": 1, "skipped": 0, "failed": 2}
    assert (layout.spectrograms_dir / "good.png").exists()
    for clip in (damaged, not_finite):
        logged = [r for r in caplog.records if str(clip) in r.getMessage()]
        assert logged
        assert all(r.exc_info for r in logged)


def _png(*chunks: tuple[bytes, bytes]) -> bytes:
    body = b"".join(
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data))
        for kind, data in chunks
    )
    return b"\x89PNG\r\n\x1a\n" + body


def _size(width: int, height: int) -> tuple[bytes, bytes]:
    return b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"not a picture", id="text"),
        pytest.param(_png(_size(4, 4)), id="no-pixels"),
        pytest.param(_png((b"IHDR", b"\0" * 5)), id="short-header"),
        pytest.param(_png(_size(4, 4), (b"\0\1\2\3", b"")), id="bad-chunk"),
        pytest.param(
            _png(_size(100000, 100000), (b"IDAT", b"")), id="too-large"
        ),
    ],
)
def test_damaged_cached_png_is_logged_and_drawn_from_the_clip(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: bytes
) -> None:
    from turkey_audio_detection.app import (
        CANVAS_HEIGHT,
        CANVAS_WIDTH,
        _spectrogram_pil_for_clip,
    )

    clip = tmp_path / "clips" / "itm.wav"
    clip.parent.mkdir()
    _make_wav(clip)
    cached = tmp_path / "spectrograms" / "itm.png"
    cached.parent.mkdir()
    cached.write_bytes(content)

    img = _spectrogram_pil_for_clip(clip, "itm")

    assert img is not None
    assert img.size == (CANVAS_WIDTH, CANVAS_HEIGHT)
    logged = [r for r in caplog.records if str(cached) in r.getMessage()]
    assert logged
    assert all(r.exc_info for r in logged)
