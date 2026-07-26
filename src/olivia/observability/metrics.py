"""Latency instrumentation for the voice pipeline (Phase 1.6, Sprint 0 §4.3).

Two views of the same measurements, deliberately kept in one vocabulary:

* ``LatencyMetrics`` — one process-wide collector of rolling windows, exposed
  by /health. The runtime view.
* ``TurnTimer`` — per-turn stage marks written as one JSON row per turn. The
  baseline view, used by the Sprint 0 harness and the silence sweep.

tools/bench.py is the third, per-commit historical view. Same stages, same
names, everywhere.
"""

import json
import logging
import math
import os
import statistics
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Optional

log = logging.getLogger("observability.metrics")

_WINDOW = 50  # rolling samples kept per stage

STAGES = (
    "endpoint_ms",       # last voiced frame -> utterance finalised (VAD silence window)
    "stt_ms",            # speech-end -> transcript
    "memory_ms",         # speech-end -> memory context retrieved
    "llm_ttft_ms",       # request -> first token
    "llm_total_ms",      # request -> last token
    "first_sentence_ms",  # speech-end -> first sentence leaves the buffer
    "tts_ttfb_ms",       # sentence queued -> first audio chunk
    "voice_to_voice_ms",  # user speech end -> first audio to client
)


class LatencyMetrics:
    """Thread-safe rolling latency windows keyed by stage name."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: Dict[str, Deque[float]] = {s: deque(maxlen=_WINDOW) for s in STAGES}

    def record(self, stage: str, ms: float) -> None:
        """Record one sample against a declared stage.

        An undeclared stage name is a bug, not a typo to absorb: `memory_ms`
        was recorded here for a day while STAGES did not list it, so every
        sample was dropped and /health reported a pipeline with no memory
        step in it. Warn loudly rather than swallow (Momentum Rule 7);
        tests/unit/test_metrics.py asserts no such name reaches production.
        """
        if stage not in self._samples:
            log.warning(
                f"Dropping latency sample for undeclared stage '{stage}' — "
                f"add it to observability.metrics.STAGES"
            )
            return
        if ms < 0:
            return
        with self._lock:
            self._samples[stage].append(ms)

    def averages(self) -> Dict[str, Dict[str, float]]:
        """Rolling mean + p95 + count per stage that has data."""
        out: Dict[str, Dict[str, float]] = {}
        with self._lock:
            for stage, samples in self._samples.items():
                if not samples:
                    continue
                ordered = sorted(samples)
                p95_idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * 0.95) - 1))
                out[stage] = {
                    "avg_ms": round(statistics.mean(ordered), 1),
                    "p95_ms": round(ordered[p95_idx], 1),
                    "n": len(ordered),
                }
        return out

    def reset(self) -> None:
        """Clear all windows (tests)."""
        with self._lock:
            for samples in self._samples.values():
                samples.clear()


# -- per-turn marks (Sprint 0 §4.3) -----------------------------------------

# The eight marks, in pipeline order. `speech_end` is the base: every other
# mark is reported as milliseconds after the last voiced frame, which is the
# only origin that includes the endpoint decision. Everything the pipeline
# measured before this existed started at `endpoint_decided`, so the VAD
# silence window — the largest single term — sat outside the instrumented
# window entirely.
TURN_MARKS = (
    "speech_end",        # VAD saw the LAST voiced frame (not when it decided)
    "endpoint_decided",  # the silence timeout concluded the utterance
    "stt_done",          # transcription text available
    "context_done",      # memory + search enrichment finished
    "llm_first_token",   # first streamed token
    "first_sentence",    # SentenceBuffer emitted sentence 1
    "tts_first_audio",   # first audio chunk from TTS
    "playback_start",    # client reported the speaker producing sound
)

_TURN_LOG_ENV = "OLIVIA_LATENCY_LOG"


def get_turn_log_path() -> Optional[Path]:
    """Where per-turn rows are written, or None when the harness is off.

    Opt-in via OLIVIA_LATENCY_LOG so normal runs and the test suite do not
    accumulate a log file as a side effect.
    """
    raw = os.environ.get(_TURN_LOG_ENV, "").strip()
    return Path(raw) if raw else None


class TurnTimer:
    """Stage marks for one conversational turn, committed as one JSONL row.

    Marks are always collected (they cost a perf_counter call); the row is
    only written when OLIVIA_LATENCY_LOG names a file. `mark` returns the
    timestamp it recorded so callers can derive rolling-window samples from
    the same reading rather than taking a second one.
    """

    def __init__(self, path: Optional[Path] = None):
        self._path = path if path is not None else get_turn_log_path()
        self._marks: Dict[str, float] = {}

    def mark(self, stage: str, ts: Optional[float] = None) -> float:
        """Record `stage` at `ts` (default: now) and return the timestamp."""
        if stage not in TURN_MARKS:
            log.warning(f"Unknown turn mark '{stage}' — add it to TURN_MARKS")
        at = time.perf_counter() if ts is None else ts
        self._marks[stage] = at
        return at

    def elapsed_ms(self, stage: str, since: str) -> Optional[float]:
        """Milliseconds between two recorded marks, or None if either is absent."""
        if stage not in self._marks or since not in self._marks:
            return None
        return (self._marks[stage] - self._marks[since]) * 1000

    def row(self, **extra: object) -> Dict[str, object]:
        """Build the JSON row: every mark in milliseconds after `speech_end`."""
        if not self._marks:
            return dict(extra)
        base_name = "speech_end" if "speech_end" in self._marks else None
        if base_name is None:
            # An utterance cut off by MAX_UTTERANCE_S has no silence window,
            # so there is no last-voiced-frame mark. Report against the
            # earliest mark and say so, rather than silently rebasing.
            base_name = min(self._marks, key=lambda k: self._marks[k])
        base = self._marks[base_name]
        row: Dict[str, object] = {"base": base_name}
        for stage in TURN_MARKS:
            if stage in self._marks:
                row[stage] = round((self._marks[stage] - base) * 1000, 1)
        row.update(extra)
        return row

    def commit(self, **extra: object) -> Optional[Dict[str, object]]:
        """Append the row to the turn log. Returns the row, or None if off."""
        if self._path is None:
            return None
        row = self.row(**extra)
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError as e:
            log.warning(f"Could not write turn log to {self._path}: {e}")
            return None
        return row


def peak_vram_mb() -> Optional[float]:
    """Peak CUDA allocation since the last reset, in MB, or None without CUDA.

    Read per turn by the voice path: DoD row 4 caps VRAM creep at 500 MB, and
    on 8 GB the Ollama + TTS residency leaves little room to absorb a leak.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except (ImportError, RuntimeError) as e:
        log.debug(f"VRAM probe unavailable ({type(e).__name__}: {e})")
        return None


def reset_peak_vram() -> None:
    """Reset the CUDA peak-allocation counter so the next turn measures itself."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except (ImportError, RuntimeError) as e:
        log.debug(f"VRAM reset unavailable ({type(e).__name__}: {e})")


_metrics: Optional[LatencyMetrics] = None
_metrics_lock = threading.Lock()


def get_metrics() -> LatencyMetrics:
    """Process-wide metrics singleton."""
    global _metrics
    if _metrics is None:
        with _metrics_lock:
            if _metrics is None:
                _metrics = LatencyMetrics()
    return _metrics
