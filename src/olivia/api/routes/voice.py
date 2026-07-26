"""/ws/voice — full-duplex voice pipeline over WebSocket (Phase 1.3/1.4).

Protocol
--------
Client -> server:
  binary frames : raw audio, 16 kHz mono s16le PCM (any chunk size)
  text frames   : JSON control events
    {"type": "start"}            begin a capture session
    {"type": "stop"}             end the capture session
    {"type": "ping"}             keepalive; answered with {"type": "pong"}

Server -> client:
  text frames   : JSON control events
    {"type": "ready"}                              session accepted
    {"type": "speech_start"}                       VAD detected user speech
    {"type": "transcript_final", "text": ...}      utterance transcribed
    {"type": "token", "text": ...}                 LLM token
    {"type": "audio_start", "sample_rate": N, "format": "s16le"}
    {"type": "audio_end"}
    {"type": "done"}                               response complete
    {"type": "barge_in"}                           user interrupted playback
    {"type": "error", "message": ...}
  binary frames : TTS audio, mono s16le PCM at the announced sample_rate
    (only between audio_start and audio_end)

transcript_partial is reserved in the protocol but not emitted yet —
faster-whisper is not a streaming decoder.

Audio playback happens CLIENT-side: the server never touches the speaker
for WS sessions, which is what makes the backend containerizable later.
"""

import asyncio
import json
import logging
import time
from typing import Optional

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from olivia.api.container import get_container
from olivia.api.routes.chat import (
    _create_bg_task,
    _fetch_memory_context,
    _store_conversation,
)
from olivia.observability.metrics import (
    TurnTimer,
    get_metrics,
    peak_vram_mb,
    reset_peak_vram,
)
from olivia.text.sentence_buffer import SentenceBuffer
from olivia.text.tts_sanitizer import sanitize_for_tts

log = logging.getLogger("api.voice")

router = APIRouter(tags=["voice"])

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512  # Silero VAD v5 operates on 512-sample windows @16k

# Defaults for the tunable values live in RuntimeSettings (settings_service);
# these constants remain as fixed limits / documented defaults
SILENCE_END_S = 0.5                       # default; runtime value from settings
MIN_SPEECH_S = 0.3                        # shorter bursts are discarded
BARGE_IN_CONFIRM_CHUNKS = 5               # default; runtime value from settings
MAX_UTTERANCE_S = 30.0

_INT16_MAX = np.float32(32767.0)


class VoiceSession:
    """One WebSocket voice session: VAD -> STT -> LLM -> TTS -> client audio."""

    def __init__(self, ws: WebSocket):
        self.ws = ws
        self._vad_model = None
        self._buf = np.empty(0, dtype=np.float32)      # unprocessed samples
        self._speech: list[np.ndarray] = []            # current utterance
        self._speaking = False
        self._silence_chunks = 0
        self._speech_confirm = 0
        self._response_task: Optional[asyncio.Task] = None
        self._tts_playing = False
        # perf_counter of the last chunk the VAD scored as speech. This is the
        # `speech_end` origin: everything else in the turn is measured from the
        # last voiced frame, not from the moment the silence window expired.
        self._last_voiced_at: Optional[float] = None
        self._turn: Optional[TurnTimer] = None  # marks for the in-flight turn

    # -- lifecycle -------------------------------------------------------------

    async def run(self) -> None:
        """Load VAD, then route incoming frames until the client disconnects."""
        from olivia.core.speech.stt import _get_silero_vad

        loop = asyncio.get_running_loop()
        self._vad_model = await loop.run_in_executor(None, _get_silero_vad)
        await self._send({"type": "ready"})

        while True:
            message = await self.ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if (data := message.get("bytes")) is not None:
                await self._on_audio(data)
            elif (text := message.get("text")) is not None:
                await self._on_control(text)

    async def close(self) -> None:
        """Cancel any in-flight response task."""
        await self._cancel_response()

    # -- inbound ---------------------------------------------------------------

    async def _on_control(self, text: str) -> None:
        try:
            event = json.loads(text)
        except json.JSONDecodeError:
            await self._send({"type": "error", "message": "malformed control frame"})
            return

        kind = event.get("type")
        if kind == "ping":
            await self._send({"type": "pong"})
        elif kind == "playback_start":
            # The client heard the first audio buffer. Control frames are read
            # by run() while _respond streams, so this normally lands before
            # the turn row is committed; if it doesn't, the mark is absent
            # rather than guessed.
            if self._turn is not None:
                self._turn.mark("playback_start")
        elif kind == "stop":
            await self._cancel_response()
            self._reset_capture()
        elif kind == "start":
            self._reset_capture()

    async def _on_audio(self, data: bytes) -> None:
        """Feed incoming PCM through VAD; dispatch utterances downstream."""
        pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32) / _INT16_MAX
        self._buf = np.concatenate([self._buf, pcm])

        while len(self._buf) >= CHUNK_SAMPLES:
            chunk, self._buf = self._buf[:CHUNK_SAMPLES], self._buf[CHUNK_SAMPLES:]
            await self._process_chunk(chunk)

    async def _process_chunk(self, chunk: np.ndarray) -> None:
        import torch

        from olivia.api.services.settings import get_settings_service

        settings = get_settings_service().get()
        loop = asyncio.get_running_loop()
        threshold = (
            min(settings.vad_threshold + 0.2, 0.95)
            if self._tts_playing
            else settings.vad_threshold
        )

        def _vad() -> float:
            with torch.no_grad():
                return float(self._vad_model(torch.from_numpy(chunk.copy()), SAMPLE_RATE))

        speech_prob = await loop.run_in_executor(None, _vad)
        is_speech = speech_prob > threshold

        if self._tts_playing:
            # Barge-in guard: require N consecutive confident chunks so
            # residual echo can't interrupt playback (Phase 1.4)
            if is_speech:
                self._speech_confirm += 1
                if self._speech_confirm >= settings.barge_in_confirm_chunks:
                    await self._barge_in()
            else:
                self._speech_confirm = 0
            if self._tts_playing:
                return  # don't capture while the assistant is audible

        chunk_s = CHUNK_SAMPLES / SAMPLE_RATE
        if is_speech:
            if not self._speaking:
                self._speaking = True
                self._speech = []
                await self._send({"type": "speech_start"})
            self._silence_chunks = 0
            self._speech.append(chunk)
            self._last_voiced_at = time.perf_counter()
            if len(self._speech) * chunk_s > MAX_UTTERANCE_S:
                await self._end_utterance()
        elif self._speaking:
            self._silence_chunks += 1
            self._speech.append(chunk)  # keep trailing context for STT
            if self._silence_chunks * chunk_s >= settings.silence_end_s:
                await self._end_utterance()

    # -- pipeline ---------------------------------------------------------------

    async def _end_utterance(self) -> None:
        # Speech duration excludes the trailing silence chunks kept for STT context
        speech_chunks = len(self._speech) - self._silence_chunks
        audio = np.concatenate(self._speech) if self._speech else np.empty(0, np.float32)

        # Capture both ends of the endpoint decision before _reset_capture
        # clears them. The gap between these two marks is the VAD silence
        # window - the largest single latency term in the pipeline and, until
        # this existed, the only one nothing measured (Sprint 0 §3.1).
        turn = TurnTimer()
        if self._last_voiced_at is not None:
            turn.mark("speech_end", self._last_voiced_at)
        endpoint_decided = turn.mark("endpoint_decided")
        self._reset_capture()

        if speech_chunks * (CHUNK_SAMPLES / SAMPLE_RATE) < MIN_SPEECH_S:
            return

        if (endpoint_ms := turn.elapsed_ms("endpoint_decided", "speech_end")) is not None:
            get_metrics().record("endpoint_ms", endpoint_ms)

        await self._cancel_response()
        self._response_task = asyncio.create_task(self._respond(audio, turn, endpoint_decided))

    async def _respond(
        self,
        audio: np.ndarray,
        turn: Optional[TurnTimer] = None,
        utterance_end: Optional[float] = None,
    ) -> None:
        """STT -> LLM -> TTS for one utterance; streams everything to the client."""
        container = get_container()
        stt, llm, tts = container.stt, container.llm, container.tts
        turn = turn if turn is not None else TurnTimer()
        self._turn = turn
        utterance_end = time.perf_counter() if utterance_end is None else utterance_end
        reset_peak_vram()

        try:
            if not (stt and stt.is_initialized()):
                await self._send({"type": "error", "message": "STT not ready"})
                return

            text = await stt.transcribe_numpy(audio)
            # Rolling stages stay measured from the endpoint decision so /health
            # remains comparable with samples taken before the turn log existed;
            # the TurnTimer rebases everything onto speech_end for the baseline.
            get_metrics().record("stt_ms", (turn.mark("stt_done") - utterance_end) * 1000)
            if not text.strip():
                return
            await self._send({"type": "transcript_final", "text": text})

            if not llm:
                await self._send({"type": "error", "message": "LLM not ready"})
                return

            # Retrieve memory before generating, exactly as POST /api/chat does.
            # Without this the voice path stored every conversation and read none
            # of them back, so the flagship interaction was the one with no
            # recall - DoD row 5 passed over HTTP and failed over the socket.
            mem_ctx = ""
            if container.memory:
                mem_ctx = await _fetch_memory_context(container.memory, text)
            get_metrics().record(
                "memory_ms", (turn.mark("context_done") - utterance_end) * 1000
            )

            sent_buf = SentenceBuffer()
            first_audio_sent = False
            llm_start = time.perf_counter()
            first_token = None
            chunks: list[str] = []

            async def speak(sentence: str) -> None:
                nonlocal first_audio_sent
                clean = sanitize_for_tts(sentence)
                if not clean or not (tts and tts.is_initialized()):
                    return
                pcm = await tts.synthesize_f32(clean)
                if pcm is None or len(pcm) == 0:
                    return
                if not first_audio_sent:
                    first_audio_sent = True
                    get_metrics().record(
                        "voice_to_voice_ms",
                        (turn.mark("tts_first_audio") - utterance_end) * 1000,
                    )
                    await self._send(
                        {
                            "type": "audio_start",
                            "sample_rate": tts.config.sample_rate,
                            "format": "s16le",
                        }
                    )
                    self._tts_playing = True
                    self._speech_confirm = 0
                await self.ws.send_bytes(
                    (np.clip(pcm, -1.0, 1.0) * _INT16_MAX).astype(np.int16).tobytes()
                )

            first_sentence_sent = False
            async for tok in llm.chat_stream(message=text, context=mem_ctx or None):
                if first_token is None:
                    first_token = turn.mark("llm_first_token")
                    get_metrics().record("llm_ttft_ms", (first_token - llm_start) * 1000)
                chunks.append(tok)
                await self._send({"type": "token", "text": tok})
                for sentence in sent_buf.add(tok):
                    if not first_sentence_sent:
                        first_sentence_sent = True
                        # C2 turned first-audio latency into full-response
                        # latency by never emitting sentence 1. This mark is
                        # what would have made that visible.
                        get_metrics().record(
                            "first_sentence_ms",
                            (turn.mark("first_sentence") - utterance_end) * 1000,
                        )
                    await speak(sentence)

            get_metrics().record("llm_total_ms", (time.perf_counter() - llm_start) * 1000)
            if tail := sent_buf.flush():
                if not first_sentence_sent:
                    # A response short enough to carry no terminator arrives
                    # entirely through flush(). Without this the whole class of
                    # short answers would report no first_sentence at all.
                    first_sentence_sent = True
                    get_metrics().record(
                        "first_sentence_ms",
                        (turn.mark("first_sentence") - utterance_end) * 1000,
                    )
                await speak(tail)

            if first_audio_sent:
                await self._send({"type": "audio_end"})
                self._tts_playing = False
            await self._send({"type": "done"})

            if container.memory and chunks:
                _create_bg_task(_store_conversation(container.memory, text, "".join(chunks)))

        except asyncio.CancelledError:
            self._tts_playing = False
            raise
        except Exception as e:
            log.error(f"Voice pipeline error: {e}", exc_info=True)
            self._tts_playing = False
            try:
                await self._send({"type": "error", "message": str(e)})
            except Exception:
                pass
        finally:
            # Commit even on error or barge-in: a turn that died halfway is
            # exactly the turn worth having a row for. silence_end_s rides
            # along so the sweep's three runs can share one log file and still
            # be separable afterwards.
            from olivia.api.services.settings import get_settings_service

            turn.commit(
                peak_vram_mb=peak_vram_mb(),
                silence_end_s=get_settings_service().get().silence_end_s,
            )
            if self._turn is turn:
                self._turn = None

    async def _barge_in(self) -> None:
        """User spoke over playback: kill the in-flight response (Phase 1.4)."""
        log.info("Barge-in: user speech during playback")
        self._tts_playing = False
        self._speech_confirm = 0
        await self._cancel_response()
        await self._send({"type": "barge_in"})
        # Client drops its own buffered audio on barge_in; the assistant
        # starts listening again immediately
        self._speaking = True
        self._speech = []
        self._silence_chunks = 0
        await self._send({"type": "speech_start"})

    # -- helpers -----------------------------------------------------------------

    async def _cancel_response(self) -> None:
        task, self._response_task = self._response_task, None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    def _reset_capture(self) -> None:
        self._speaking = False
        self._speech = []
        self._silence_chunks = 0
        self._speech_confirm = 0

    async def _send(self, event: dict) -> None:
        await self.ws.send_text(json.dumps(event))


@router.websocket("/ws/voice")
async def voice_ws(ws: WebSocket) -> None:
    """Full-duplex voice session."""
    await ws.accept()
    session = VoiceSession(ws)
    try:
        await session.run()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.error(f"Voice session error: {e}", exc_info=True)
    finally:
        await session.close()
        log.info("Voice session closed")
