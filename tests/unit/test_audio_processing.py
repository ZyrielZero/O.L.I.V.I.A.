"""
Unit tests for reference audio validation.
Covers the sf.info() error path, which must not mask non-libsndfile failures.
"""

import pytest
import soundfile as sf

from olivia.audio import processing
from olivia.audio.processing import ReferenceAudioValidator


@pytest.mark.unit
def test_validate_missing_file_is_invalid(tmp_path):
    """A path that does not exist fails before soundfile is touched."""
    is_valid, warnings = ReferenceAudioValidator().validate(str(tmp_path / "absent.wav"))

    assert is_valid is False
    assert warnings == ["File not found"]


@pytest.mark.unit
def test_validate_unreadable_container_is_invalid(tmp_path):
    """A file libsndfile cannot parse is reported, not raised."""
    bogus = tmp_path / "not-really-audio.wav"
    bogus.write_bytes(b"this is plain text, not a RIFF header")

    is_valid, warnings = ReferenceAudioValidator().validate(str(bogus))

    assert is_valid is False
    assert warnings[0].startswith("Cannot read file:")


@pytest.mark.unit
def test_validate_propagates_unexpected_error(tmp_path, monkeypatch):
    """A failure that isn't a file/format problem is no longer swallowed."""
    real = tmp_path / "reference.wav"
    real.write_bytes(b"placeholder")

    def exploding_info(_path):
        raise ValueError("soundfile signature changed")

    monkeypatch.setattr(processing.sf, "info", exploding_info)

    with pytest.raises(ValueError, match="soundfile signature changed"):
        ReferenceAudioValidator().validate(str(real))


@pytest.mark.unit
def test_libsndfile_error_is_a_soundfile_error():
    """The narrowed handler relies on SoundFileError covering LibsndfileError."""
    assert issubclass(sf.LibsndfileError, sf.SoundFileError)
