"""
Unit tests for the Parakeet STT backend and STTService backend selection.

`onnx_asr` and `onnxruntime` are mocked at the import boundary so nothing here
downloads a model, touches the network, or requires a GPU.
"""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from olivia.core.speech.stt_parakeet import DEFAULT_PARAKEET_MODEL, ParakeetEngine

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
TRT = "TensorrtExecutionProvider"


class FakeSession:
    """Stand-in for an onnxruntime InferenceSession."""

    def __init__(self, providers):
        self._providers = list(providers)

    def get_providers(self):
        return self._providers


def make_adapter(text="hello world", session_providers=(CUDA, CPU)):
    """Build a fake onnx-asr TextResultsAsrAdapter."""
    adapter = MagicMock()
    adapter.recognize.return_value = text
    adapter.asr = SimpleNamespace(
        _preprocessor=object(),
        _encoder=FakeSession(session_providers),
        _decoder_joint=FakeSession(session_providers),
    )
    return adapter


@contextmanager
def mocked_onnx(available=(CUDA, CPU), adapter=None):
    """Patch `onnx_asr` and `onnxruntime` in sys.modules for the block."""
    ort = MagicMock()
    ort.get_available_providers.return_value = list(available)
    onnx_asr = MagicMock()
    onnx_asr.load_model.return_value = adapter if adapter is not None else make_adapter()
    with patch.dict(sys.modules, {"onnxruntime": ort, "onnx_asr": onnx_asr}):
        yield onnx_asr


class TestParakeetProviderSelection:
    """Execution provider resolution."""

    @pytest.mark.unit
    def test_cuda_preferred_with_cpu_fallback(self):
        """CUDA is requested first, CPU always kept as fallback."""
        engine = ParakeetEngine(device="cuda")
        with mocked_onnx(available=(TRT, CUDA, CPU)):
            assert engine._resolve_providers() == [CUDA, CPU]

    @pytest.mark.unit
    def test_tensorrt_is_never_requested(self):
        """TensorRT is excluded even when available (multi-minute engine builds)."""
        engine = ParakeetEngine(device="cuda")
        with mocked_onnx(available=(TRT, CUDA, CPU)):
            assert TRT not in engine._resolve_providers()

    @pytest.mark.unit
    def test_cpu_device_uses_cpu_only(self):
        """STT_DEVICE=cpu never requests CUDA."""
        engine = ParakeetEngine(device="cpu")
        with mocked_onnx(available=(CUDA, CPU)):
            assert engine._resolve_providers() == [CPU]

    @pytest.mark.unit
    def test_falls_back_to_cpu_when_cuda_unavailable(self):
        """A CUDA request degrades to CPU instead of failing."""
        engine = ParakeetEngine(device="cuda")
        with mocked_onnx(available=(CPU,)):
            assert engine._resolve_providers() == [CPU]

    @pytest.mark.unit
    def test_auto_device_prefers_cuda(self):
        """STT_DEVICE=auto behaves like cuda-with-fallback."""
        engine = ParakeetEngine(device="auto")
        with mocked_onnx(available=(CUDA, CPU)):
            assert engine._resolve_providers() == [CUDA, CPU]


class TestParakeetLoadModel:
    """Model loading and warmup."""

    @pytest.mark.unit
    def test_load_model_passes_name_and_providers(self):
        """load_model() hands onnx-asr the model name and resolved providers."""
        engine = ParakeetEngine()
        with mocked_onnx() as onnx_asr:
            engine.load_model(warmup=False)

        onnx_asr.load_model.assert_called_once_with(
            DEFAULT_PARAKEET_MODEL, None, providers=[CUDA, CPU]
        )
        assert engine.model is not None

    @pytest.mark.unit
    def test_load_model_passes_local_dir(self):
        """A configured model_dir is forwarded as the offline path."""
        engine = ParakeetEngine(model_dir="models/parakeet")
        with mocked_onnx() as onnx_asr:
            engine.load_model(warmup=False)

        assert onnx_asr.load_model.call_args.args[1] == "models/parakeet"

    @pytest.mark.unit
    def test_load_model_records_active_provider(self):
        """The provider is read back from the live session, not from the request."""
        adapter = make_adapter(session_providers=(CPU,))
        engine = ParakeetEngine()
        with mocked_onnx(adapter=adapter):
            engine.load_model(warmup=False)

        assert engine.active_provider == CPU

    @pytest.mark.unit
    def test_warmup_runs_one_second_of_silence(self):
        """Warmup transcribes 1s of 16kHz silence."""
        adapter = make_adapter()
        engine = ParakeetEngine()
        with mocked_onnx(adapter=adapter):
            engine.load_model(warmup=True)

        adapter.recognize.assert_called_once()
        audio = adapter.recognize.call_args.args[0]
        assert audio.shape == (16000,)
        assert audio.dtype == np.float32
        assert not audio.any()

    @pytest.mark.unit
    def test_warmup_failure_is_not_fatal(self):
        """A warmup error is logged, not raised — the model stays usable."""
        adapter = make_adapter()
        adapter.recognize.side_effect = RuntimeError("no kernel image")
        engine = ParakeetEngine()
        with mocked_onnx(adapter=adapter):
            engine.load_model(warmup=True)

        assert engine.model is adapter

    @pytest.mark.unit
    def test_missing_package_raises_actionable_error(self):
        """A missing onnx-asr install produces an install hint, not ImportError."""
        engine = ParakeetEngine()
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "onnx_asr":
                raise ImportError("No module named 'onnx_asr'")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            with pytest.raises(RuntimeError, match="onnx-asr"):
                engine.load_model(warmup=False)


class TestParakeetTranscribeAudio:
    """transcribe_audio() input contract."""

    def _engine(self, adapter):
        engine = ParakeetEngine()
        engine.model = adapter
        return engine

    @pytest.mark.unit
    def test_returns_stripped_text(self):
        """Recognition output is stripped."""
        adapter = make_adapter(text="  hello there  ")
        assert self._engine(adapter).transcribe_audio(np.zeros(160, np.float32)) == "hello there"

    @pytest.mark.unit
    def test_passes_float32_at_16khz(self):
        """onnx-asr type-checks float32; the sample rate is stated explicitly."""
        adapter = make_adapter()
        audio = np.linspace(-0.5, 0.5, 320, dtype=np.float64)
        self._engine(adapter).transcribe_audio(audio)

        passed = adapter.recognize.call_args.args[0]
        assert passed.dtype == np.float32
        assert adapter.recognize.call_args.kwargs["sample_rate"] == 16000

    @pytest.mark.unit
    def test_int16_scaled_pcm_is_normalized(self):
        """Integer PCM above unit scale is divided down to [-1, 1]."""
        adapter = make_adapter()
        audio = np.array([16384, -16384, 0], dtype=np.int16)
        self._engine(adapter).transcribe_audio(audio)

        passed = adapter.recognize.call_args.args[0]
        assert passed.dtype == np.float32
        assert np.allclose(passed, [0.5, -0.5, 0.0])

    @pytest.mark.unit
    def test_unit_scale_float_is_not_rescaled(self):
        """Audio already in [-1, 1] passes through untouched."""
        adapter = make_adapter()
        audio = np.array([0.5, -0.25], dtype=np.float32)
        self._engine(adapter).transcribe_audio(audio)

        assert np.allclose(adapter.recognize.call_args.args[0], [0.5, -0.25])

    @pytest.mark.unit
    def test_multidimensional_audio_is_flattened(self):
        """A (N, 1) capture buffer is flattened to mono 1-D."""
        adapter = make_adapter()
        audio = np.zeros((240, 1), dtype=np.float32)
        self._engine(adapter).transcribe_audio(audio)

        assert adapter.recognize.call_args.args[0].shape == (240,)

    @pytest.mark.unit
    def test_empty_audio_returns_empty_string(self):
        """Empty audio short-circuits instead of reaching the model."""
        adapter = make_adapter()
        assert self._engine(adapter).transcribe_audio(np.array([], dtype=np.float32)) == ""
        adapter.recognize.assert_not_called()

    @pytest.mark.unit
    def test_lazy_loads_model_when_unloaded(self):
        """transcribe_audio() loads the model if initialize() was skipped."""
        adapter = make_adapter(text="lazy")
        engine = ParakeetEngine()
        with mocked_onnx(adapter=adapter):
            assert engine.transcribe_audio(np.zeros(160, np.float32)) == "lazy"


class TestSTTServiceBackendSelection:
    """STTService picks an engine from the configured backend."""

    @pytest.mark.unit
    def test_default_backend_is_whisper(self):
        """The default stays whisper until the bench-gated flip."""
        from olivia.api.services.stt import STTService

        assert STTService().backend == "whisper"

    @pytest.mark.unit
    def test_whisper_backend_builds_stt_engine(self):
        """backend=whisper builds the faster-whisper engine with its config."""
        from olivia.api.services.stt import STTService
        from olivia.core.speech.stt import STTEngine

        service = STTService(
            model_size="medium.en", device="cpu", compute_type="int8", backend="whisper"
        )
        engine = service._build_engine()

        assert isinstance(engine, STTEngine)
        assert engine.model_size == "medium.en"
        assert engine.compute_type == "int8"

    @pytest.mark.unit
    def test_parakeet_backend_builds_parakeet_engine(self):
        """backend=parakeet builds ParakeetEngine and ignores whisper-only config."""
        from olivia.api.services.stt import STTService

        service = STTService(
            model_size="medium.en", device="cuda", compute_type="int8", backend="parakeet"
        )
        engine = service._build_engine()

        assert isinstance(engine, ParakeetEngine)
        assert engine.device == "cuda"
        assert engine.model_name == DEFAULT_PARAKEET_MODEL

    @pytest.mark.unit
    def test_invalid_backend_rejected(self):
        """An unknown backend fails at construction, not at first transcription."""
        from olivia.api.services.stt import STTService

        with pytest.raises(ValueError, match="backend must be one of"):
            STTService(backend="wav2vec")

    @pytest.mark.unit
    def test_backend_is_case_insensitive(self):
        """Backend names normalize to lowercase like the config validator."""
        from olivia.api.services.stt import STTService

        assert STTService(backend="Parakeet").backend == "parakeet"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_parakeet_service_transcribes_via_engine(self):
        """The async wrapper drives ParakeetEngine through the shared contract."""
        from olivia.api.services.stt import STTService

        service = STTService(backend="parakeet")
        with mocked_onnx(adapter=make_adapter(text="parakeet speaking")):
            await service.initialize()
            assert service.is_initialized() is True
            assert await service.transcribe_numpy(np.zeros(160, np.float32)) == "parakeet speaking"

    @pytest.mark.unit
    @pytest.mark.asyncio
    async def test_parakeet_init_failure_wraps_in_service_error(self):
        """Init error wrapping is identical to the whisper backend."""
        from olivia.api.errors import ServiceInitializationError
        from olivia.api.services.stt import STTService

        ort = MagicMock()
        ort.get_available_providers.return_value = [CPU]
        onnx_asr = MagicMock()
        onnx_asr.load_model.side_effect = OSError("model download failed")

        service = STTService(backend="parakeet")
        with patch.dict(sys.modules, {"onnxruntime": ort, "onnx_asr": onnx_asr}):
            with pytest.raises(ServiceInitializationError):
                await service.initialize()


class TestSTTBackendConfig:
    """APIConfig validation for STT_BACKEND."""

    @pytest.mark.unit
    def test_default_is_whisper(self):
        """STT_BACKEND defaults to whisper."""
        from olivia.settings.api import APIConfig

        assert APIConfig().STT_BACKEND == "whisper"

    @pytest.mark.unit
    def test_parakeet_accepted_and_normalized(self):
        """STT_BACKEND accepts parakeet and lowercases it."""
        from olivia.settings.api import APIConfig

        assert APIConfig(STT_BACKEND="PARAKEET").STT_BACKEND == "parakeet"

    @pytest.mark.unit
    def test_invalid_backend_rejected(self):
        """An unknown STT_BACKEND fails validation at startup."""
        from pydantic import ValidationError

        from olivia.settings.api import APIConfig

        with pytest.raises(ValidationError):
            APIConfig(STT_BACKEND="wav2vec")


class TestParakeetEndToEnd:
    """Real model, real GPU — dev machine only."""

    @pytest.mark.gpu
    @pytest.mark.slow
    def test_transcribes_silence_without_error(self):
        """A real load + transcribe round-trip on the CUDA provider."""
        pytest.importorskip("onnx_asr")
        pytest.importorskip("onnxruntime")

        engine = ParakeetEngine(device="cuda")
        engine.load_model(warmup=True)

        assert engine.active_provider is not None
        # Silence transcribes to empty text; the assertion is that the ONNX
        # graph runs end to end and returns a str.
        assert isinstance(engine.transcribe_audio(np.zeros(16000, dtype=np.float32)), str)
