"""
Unit tests for the persistent audio output sink.
Covers the device-close error path, which must not mask non-PortAudio failures.
"""

import numpy as np
import pytest
import sounddevice as sd

from olivia.audio.output import AudioOutput


class FailingStream:
    """Stand-in for sd.OutputStream whose stop() raises a chosen exception."""

    def __init__(self, exc):
        self.exc = exc
        self.closed = False

    def stop(self):
        raise self.exc

    def close(self):
        self.closed = True


@pytest.mark.unit
def test_close_swallows_portaudio_error():
    """A PortAudio failure on close is logged and the device reference is dropped."""
    out = AudioOutput(sample_rate=24000)
    out._stream = FailingStream(sd.PortAudioError("Invalid stream pointer"))

    out.close()

    assert out._stream is None


@pytest.mark.unit
def test_close_propagates_unexpected_error():
    """A non-PortAudio failure is a real bug and is no longer swallowed."""
    out = AudioOutput(sample_rate=24000)
    out._stream = FailingStream(ValueError("stream backend changed shape"))

    with pytest.raises(ValueError, match="stream backend changed shape"):
        out.close()

    # The reference is still cleared, so a later close() cannot double-stop.
    assert out._stream is None


@pytest.mark.unit
def test_flush_drops_pending_audio():
    """flush() is the barge-in primitive: queued audio disappears immediately."""
    out = AudioOutput(sample_rate=24000)
    out._chunks.append(np.zeros(1000, dtype=np.float32))
    out._drained.clear()

    out.flush()

    assert out.pending_samples == 0
    assert out.wait_drained(timeout=0)
