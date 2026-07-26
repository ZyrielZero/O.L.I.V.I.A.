"""
Unit tests for the latency instrumentation.

The load-bearing test here is test_every_recorded_stage_is_declared. `memory_ms`
was recorded by the voice path for a day while STAGES did not list it, so
record() dropped every sample through its own typo-safety guard and /health
reported a pipeline with no memory step in it. That is the shape Momentum Rule 7
exists to catch: a silent no-op whose logs report success. A grep-based test is
cheaper than a warning and cannot be ignored.
"""

import json
import re
from pathlib import Path

import pytest

from olivia.observability.metrics import (
    STAGES,
    TURN_MARKS,
    LatencyMetrics,
    TurnTimer,
    get_turn_log_path,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "olivia"

# ===== Test 1: Every stage name in production is declared =====


@pytest.mark.unit
def test_every_recorded_stage_is_declared():
    """No src/ module records a stage name that STAGES does not contain."""
    pattern = re.compile(r"""\.record\(\s*["']([a-z_]+)["']""")
    undeclared = {}

    for path in SRC.rglob("*.py"):
        for stage in pattern.findall(path.read_text(encoding="utf-8")):
            if stage not in STAGES:
                undeclared.setdefault(stage, []).append(path.name)

    assert not undeclared, (
        f"stages recorded but not declared in STAGES: {undeclared}. "
        f"record() drops these silently — declare them or fix the name."
    )


@pytest.mark.unit
def test_every_turn_mark_in_production_is_declared():
    """No src/ module marks a turn stage that TURN_MARKS does not contain."""
    pattern = re.compile(r"""\.mark\(\s*["']([a-z_]+)["']""")
    undeclared = {}

    for path in SRC.rglob("*.py"):
        for mark in pattern.findall(path.read_text(encoding="utf-8")):
            if mark not in TURN_MARKS:
                undeclared.setdefault(mark, []).append(path.name)

    assert not undeclared, f"turn marks used but not declared: {undeclared}"


# ===== Test 2: The guard warns rather than swallowing =====


@pytest.mark.unit
def test_undeclared_stage_warns(caplog):
    """An undeclared stage is logged, not silently discarded."""
    metrics = LatencyMetrics()
    with caplog.at_level("WARNING"):
        metrics.record("not_a_real_stage_ms", 12.0)

    assert "not_a_real_stage_ms" in caplog.text
    assert metrics.averages() == {}


@pytest.mark.unit
def test_memory_ms_is_recordable():
    """Regression: the stage the voice path records must actually land."""
    metrics = LatencyMetrics()
    metrics.record("memory_ms", 42.0)

    assert metrics.averages()["memory_ms"]["n"] == 1


@pytest.mark.unit
def test_endpoint_stage_is_recordable():
    """The VAD silence window is the term Sprint 0 exists to measure."""
    metrics = LatencyMetrics()
    metrics.record("endpoint_ms", 500.0)

    assert metrics.averages()["endpoint_ms"]["avg_ms"] == 500.0


# ===== Test 3: TurnTimer rebases onto speech_end =====


@pytest.mark.unit
def test_turn_row_is_relative_to_speech_end():
    """Every mark is reported as ms after the last voiced frame."""
    timer = TurnTimer(path=None)
    timer.mark("speech_end", 100.0)
    timer.mark("endpoint_decided", 100.5)
    timer.mark("stt_done", 100.62)

    row = timer.row()

    assert row["base"] == "speech_end"
    assert row["speech_end"] == 0.0
    assert row["endpoint_decided"] == 500.0
    assert row["stt_done"] == 620.0


@pytest.mark.unit
def test_turn_row_falls_back_when_speech_end_is_missing():
    """A max-length utterance has no silence window; say so, don't guess."""
    timer = TurnTimer(path=None)
    timer.mark("endpoint_decided", 100.0)
    timer.mark("stt_done", 100.2)

    row = timer.row()

    assert row["base"] == "endpoint_decided"
    assert row["stt_done"] == 200.0


@pytest.mark.unit
def test_turn_row_keeps_marks_in_pipeline_order():
    """Rows read top-to-bottom as the pipeline runs, whatever the mark order."""
    timer = TurnTimer(path=None)
    timer.mark("tts_first_audio", 101.0)
    timer.mark("speech_end", 100.0)
    timer.mark("stt_done", 100.3)

    keys = [k for k in timer.row() if k != "base"]

    assert keys == ["speech_end", "stt_done", "tts_first_audio"]


@pytest.mark.unit
def test_elapsed_ms_returns_none_for_missing_marks():
    """A gap nothing measured reads as unmeasured, not as zero."""
    timer = TurnTimer(path=None)
    timer.mark("endpoint_decided", 100.0)

    assert timer.elapsed_ms("endpoint_decided", "speech_end") is None


# ===== Test 4: The JSONL sink =====


@pytest.mark.unit
def test_commit_is_a_noop_without_a_configured_path():
    """Normal runs and the suite must not accumulate a log file."""
    timer = TurnTimer(path=None)
    timer.mark("speech_end", 100.0)

    assert timer.commit() is None


@pytest.mark.unit
def test_commit_appends_one_json_row_per_turn(tmp_path):
    """The log is JSONL: one self-contained row per turn, appended."""
    log = tmp_path / "nested" / "latency_log.jsonl"

    for i in range(2):
        timer = TurnTimer(path=log)
        timer.mark("speech_end", 100.0 + i)
        timer.mark("tts_first_audio", 101.0 + i)
        timer.commit(silence_end_s=0.3)

    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    assert len(rows) == 2
    assert all(r["tts_first_audio"] == 1000.0 for r in rows)
    assert all(r["silence_end_s"] == 0.3 for r in rows)


@pytest.mark.unit
def test_turn_log_path_is_opt_in(monkeypatch):
    """No env var, no log file."""
    monkeypatch.delenv("OLIVIA_LATENCY_LOG", raising=False)
    assert get_turn_log_path() is None

    monkeypatch.setenv("OLIVIA_LATENCY_LOG", "data/latency_log.jsonl")
    assert get_turn_log_path() == Path("data/latency_log.jsonl")
