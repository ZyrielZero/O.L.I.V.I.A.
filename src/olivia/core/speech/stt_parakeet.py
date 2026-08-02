"""Parakeet speech-to-text backend for O.L.I.V.I.A.

Wraps `nvidia/parakeet-tdt-0.6b-v2` served through the `onnx-asr` package on
onnxruntime. This is deliberately a torch-free path: the ONNX export runs on the
onnxruntime CUDA execution provider, so it does not add a resident torch model to
the VRAM budget the way a NeMo/torch checkpoint would.

`ParakeetEngine` mirrors the `load_model()` / `transcribe_audio()` surface of
`olivia.core.speech.stt.STTEngine` so the two are interchangeable behind
`olivia.api.services.stt.STTService`.
"""

from typing import Any, List, Optional

import numpy as np

from olivia.observability.logger import get_logger

# Model name understood by onnx_asr's resolver; maps to the HF repo
# `istupakov/parakeet-tdt-0.6b-v2-onnx`.
DEFAULT_PARAKEET_MODEL = "nemo-parakeet-tdt-0.6b-v2"

_CUDA_PROVIDER = "CUDAExecutionProvider"
_CPU_PROVIDER = "CPUExecutionProvider"

# 16 kHz mono is the only rate the pipeline produces and what the model expects.
_SAMPLE_RATE = 16000


class ParakeetEngine:
    """Speech-to-text engine backed by Parakeet TDT 0.6B v2 on onnxruntime.

    Attributes:
        model_name: onnx-asr model identifier to load.
        device: Requested device ("cuda", "cpu" or "auto"). "auto" and "cuda"
            both prefer the CUDA execution provider and fall back to CPU.
        model_dir: Optional local directory holding the ONNX model files. When
            set and present, onnx-asr loads offline instead of downloading.
        model: The loaded onnx-asr adapter, or None before `load_model()`.
        sample_rate: Audio sample rate the engine expects (16 kHz).
        active_provider: Execution provider onnxruntime actually selected, or
            None before the model is loaded.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_PARAKEET_MODEL,
        device: str = "cuda",
        model_dir: Optional[str] = None,
    ):
        self.log = get_logger("stt")
        self.model_name = model_name
        self.device = device
        self.model_dir = model_dir
        self.model: Any = None
        self.sample_rate = _SAMPLE_RATE
        self.active_provider: Optional[str] = None
        self.log.info(f"Parakeet STT engine initialized (model: {model_name}, device: {device})")

    def _resolve_providers(self) -> List[str]:
        """Choose onnxruntime execution providers for the requested device.

        CPU is always appended so a missing or unusable CUDA provider degrades to
        CPU inference instead of failing to load. TensorRT is deliberately not
        requested: its per-shape engine build costs minutes on first use, which
        would land on the voice path.

        Returns:
            Ordered execution provider names to hand to onnx_asr.load_model().

        Raises:
            RuntimeError: If onnxruntime is not installed.
        """
        try:
            import onnxruntime as rt
        except ImportError as e:
            raise RuntimeError(
                "onnxruntime is required for the parakeet STT backend. "
                "Install onnxruntime-gpu (see requirements.txt)."
            ) from e

        available = set(rt.get_available_providers())

        if self.device == "cpu":
            return [_CPU_PROVIDER]

        if _CUDA_PROVIDER not in available:
            self.log.warning(
                f"STT_DEVICE={self.device} requested but {_CUDA_PROVIDER} is not available "
                f"(onnxruntime reports {sorted(available)}); falling back to CPU"
            )
            return [_CPU_PROVIDER]

        return [_CUDA_PROVIDER, _CPU_PROVIDER]

    def _detect_active_provider(self) -> Optional[str]:
        """Read back the execution provider onnxruntime bound the model to.

        onnxruntime silently drops a requested provider it cannot initialise, so
        the only trustworthy answer comes from the live inference sessions rather
        than from what was requested.

        Returns:
            The first provider of the model's first inference session, or None if
            no session could be inspected.
        """
        asr = getattr(self.model, "asr", None)
        if asr is None:
            return None

        for value in vars(asr).values():
            get_providers = getattr(value, "get_providers", None)
            if callable(get_providers):
                providers = get_providers()
                if providers:
                    return str(providers[0])
        return None

    def load_model(self, warmup: bool = True) -> None:
        """Load the Parakeet ONNX model with optional warmup.

        Args:
            warmup: If True, run a dummy transcription so the first real
                utterance does not pay the session's first-inference cost.

        Raises:
            RuntimeError: If the `onnx-asr` package is not installed.
        """
        try:
            import onnx_asr
        except ImportError as e:
            raise RuntimeError(
                "onnx-asr is required for the parakeet STT backend. "
                "Install it with: pip install onnx-asr"
            ) from e

        providers = self._resolve_providers()
        self.log.info(
            f"Loading Parakeet model '{self.model_name}' (providers: {', '.join(providers)})..."
        )
        self.model = onnx_asr.load_model(
            self.model_name,
            self.model_dir,
            providers=providers,
        )

        self.active_provider = self._detect_active_provider()
        self.log.info(f"Parakeet model loaded (active provider: {self.active_provider or 'unknown'})")

        if warmup:
            self._warmup_model()

    def _warmup_model(self) -> None:
        """Run a dummy transcription to warm up the onnxruntime sessions.

        One second of silence is enough to allocate the CUDA context and build
        the session's kernels, which removes the first-utterance latency spike.
        """
        self.log.info("Warming up Parakeet model...")
        try:
            warmup_audio = np.zeros(_SAMPLE_RATE, dtype=np.float32)
            self.model.recognize(warmup_audio, sample_rate=_SAMPLE_RATE)
            self.log.info("Parakeet model warmed up")
        except Exception as e:  # noqa: BLE001 — warmup is best-effort; a failure here
            # must not block startup, and onnxruntime/onnx-asr raise a wide and
            # undocumented set of types (RuntimeException, Fail, ValueError, OSError).
            self.log.warning(f"Parakeet warmup failed (non-fatal): {type(e).__name__}: {e}")

    def transcribe_audio(self, audio_data: np.ndarray) -> str:
        """Transcribe mono 16 kHz audio to text.

        Accepts the same inputs as `STTEngine.transcribe_audio`: a float32 array
        in [-1, 1], or an integer/PCM-scaled array which is normalised here.

        Args:
            audio_data: Mono audio samples at 16 kHz.

        Returns:
            The transcribed text, stripped. Empty string for empty audio.

        Raises:
            RuntimeError: If the model could not be loaded.
        """
        if self.model is None:
            self.load_model()

        model = self.model
        if model is None:
            raise RuntimeError("Failed to load Parakeet model")

        # onnx-asr type-checks the array: anything but a float32 ndarray raises
        # WrongDataTypeError, so the cast is required rather than defensive.
        audio = np.ascontiguousarray(audio_data, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return ""
        peak = float(np.abs(audio).max())
        if peak > 1.0:
            audio = audio / 32768.0

        result = model.recognize(audio, sample_rate=_SAMPLE_RATE)
        return str(result).strip()
