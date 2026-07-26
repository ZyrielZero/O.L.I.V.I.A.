"""Evaluation harnesses: WER, personality consistency, TTS and memory quality.

Used by the Sprint 1 STT A/B and the Sprint 4 personality gate. Not a pytest suite."""

from .quality import (
    LLMQualityResult,
    # LLM
    LLMQualityTester,
    MemoryQualityResult,
    # Memory
    MemoryQualityTester,
    # Suite
    QualitySuiteResult,
    STTQualityResult,
    # STT
    STTQualityTester,
    TTSQualityResult,
    # TTS
    TTSQualityTester,
    calculate_wer,
    normalize_text,
)

__all__ = [
    "STTQualityTester",
    "STTQualityResult",
    "calculate_wer",
    "normalize_text",
    "LLMQualityTester",
    "LLMQualityResult",
    "TTSQualityTester",
    "TTSQualityResult",
    "MemoryQualityTester",
    "MemoryQualityResult",
    "QualitySuiteResult",
]
