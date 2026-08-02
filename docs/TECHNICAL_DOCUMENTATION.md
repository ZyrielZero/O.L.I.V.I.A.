# O.L.I.V.I.A. Technical Reference

**O.L.I.V.I.A.** — Offline Local Intelligent Voice Interactive Assistant.
Package version `1.0.0`, Python 3.11 only.

Module-level reference: what each module contains, the contracts between them,
and the constants that matter. Structure and data flow live in
[ARCHITECTURE.md](ARCHITECTURE.md) and are not repeated here. Roadmap and sprint
conclusions live in [MASTER_PLAN.md](MASTER_PLAN.md),
[SPRINT_LOG.md](SPRINT_LOG.md) and [REV3_CORRECTIONS.md](REV3_CORRECTIONS.md).

Where a number appears below it was read off the code. Where the code and this
file disagree, the code wins and this file is the bug.

---

## Contents

1. [core/llm — Ollama client](#1-corellm--ollama-client)
2. [core/memory — ChromaDB, dreaming, fact extraction](#2-corememory--chromadb-dreaming-fact-extraction)
3. [core/speech — STT and TTS](#3-corespeech--stt-and-tts)
4. [text — sentence buffer and TTS sanitizer](#4-text--sentence-buffer-and-tts-sanitizer)
5. [audio — playback, processing, conversion](#5-audio--playback-processing-conversion)
6. [api — app, container, routes, services](#6-api--app-container-routes-services)
7. [client and ui](#7-client-and-ui)
8. [settings — startup config and persona](#8-settings--startup-config-and-persona)
9. [observability — metrics vocabulary](#9-observability--metrics-vocabulary)
10. [experimental](#10-experimental)
11. [VRAM budget](#11-vram-budget)
12. [Gates that fail builds](#12-gates-that-fail-builds)
13. [Known rough edges](#13-known-rough-edges)

---

## 1. core/llm — Ollama client

`src/olivia/core/llm/ollama_client.py`

### `ConversationManager`

```python
ConversationManager(
    system_prompt: str = "You are a helpful AI assistant.",
    model: str = "olivia-finetuned",
    host: str = "http://localhost:11434",
)
```

Owns one `httpx.AsyncClient` with `base_url=host`, timeouts
(connect 5 s, read 60 s, write 5 s, pool 10 s) and limits
(10 keepalive, 20 max connections). `history` starts as a single system message.

Methods: `chat_stream_async()`, `clear_history()`, `update_system_prompt()`,
`trim_history(keep=20)`, `close()`.

**History commit semantics.** `_build_payload()` does not mutate `history`. The
user turn and the assistant turn are appended together only after the stream
completes successfully, so a `ConnectError` or timeout cannot leave an orphaned
user message behind. `trim_history()` runs on commit and always preserves the
system message at index 0.

**Context injection** goes in as a system message inserted immediately before the
user message (`"[Background: {context}] Reply briefly."`), never as conversation
history.

**Generation defaults** (`GEN_PARAMS`):

```python
temperature    0.3
top_p          0.7
top_k          15
repeat_penalty 1.3
num_ctx        4096
num_predict    100      # 250 when a context string is supplied
```

`num_predict` is overridden by an explicit `max_tokens` argument when given.

**Stop tokens** (`STOP_TOKENS`): the Llama 3.1 markers
`<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>`,
`<|reserved_special_token`; the ChatML markers `<|im_start|>`, `<|im_end|>`; and
`\n\n\n`.

**Errors.** `httpx.ConnectError` and `httpx.TimeoutException` are re-raised as
`OllamaConnectionError`; anything else is logged and re-raised unchanged.

### Module helpers

- `check_ollama_connection(host)` / `check_ollama_connection_async(host)` — GET
  `/api/tags`, return bool. The sync variant reuses a module-level `httpx.Client`.
- `chat_simple_async(msg, system, model, host, max_tok=150)` — one-off
  non-streaming completion; returns `""` on failure.

---

## 2. core/memory — ChromaDB, dreaming, fact extraction

### 2.1 `SmartMemoryDB` — `core/memory/smart_memory.py`

Three ChromaDB collections behind one `PersistentClient`
(default path `data/memory_db`):

| Collection | Contents | TTL applied by `prune_expired()` |
|---|---|---|
| `olivia_facts` | Durable user facts | none |
| `olivia_conversations` | Raw exchanges | `conv_days=30` |
| `olivia_summaries` | Session summaries | `summary_days=365` |

Embedding function: `all-MiniLM-L6-v2` via
`SentenceTransformerEmbeddingFunction`. Every collection is created with

```python
HNSW_METADATA = {"hnsw:search_ef": 100, "hnsw:num_threads": 4}
```

because Chroma's default `search_ef` of 10 is too low for usable recall.

**Entry ids** are `{prefix}_{YYYYmmdd_HHMMSS}_{8 hex}` with prefixes `fact`,
`conv`, `summary`. `delete_entry()` routes to a collection by parsing that
prefix, so the id format is load-bearing.

**Conversation metadata** carries both `timestamp` (ISO string) and `ts_epoch`
(float). The numeric mirror exists because ChromaDB's comparison operators reject
string operands, so an ISO timestamp cannot be range-filtered server-side at all.

**Regex fact extraction.** `_FACT_PATTERNS` is a module-level list of seven
compiled patterns mapping to the categories `name`, `preference`, `dislike`,
`personal`, `instruction`. Matches shorter than 3 or longer than 99 characters
are discarded.

**Duplicate detection.** `is_duplicate_fact()` for one fact,
`batch_check_duplicates(facts, threshold=0.3)` for many — a single batched
`query()` rather than n queries. Distance below the threshold means duplicate.

**`search_all(query, n_results=3)`.** The three tiers are queried in parallel on a
3-worker `ThreadPoolExecutor` (5 s per-future timeout), then merged in a fixed
priority order — facts, then summaries, then conversations — before truncating to
`n_results`. Completion order must not decide which tier survives the cut. Facts
and summaries clamp to `min(2, count)`; querying for more results than the index
holds makes hnswlib fail intermittently on small indexes.
`get_relevant_context()` is an alias.

**Reads that must be newest-first.** `get_recent_conversations()` and
`get_summaries()` go through `_get_newest_docs()`, which fetches ids+metadata,
sorts by `timestamp`, then fetches only the documents it needs. A plain
`.get(limit=n)` returns an arbitrary first-n, and sorting that afterwards yields
the *oldest* rows. The listing branch of `browse_entries()` needs the same
ordering but does **not** call the helper — it inlines its own fetch, sort and
refetch so it can carry metadata through alongside the documents. Two copies of
the same ordering logic; change one and check the other.

**Other surface:** `add_fact`, `get_all_facts`, `add_conversation`,
`search_conversations`, `add_summary`, `get_startup_context`, `browse_entries`,
`delete_entry`, `db_size_bytes`, `backup(max_backups=3)`, `prune_expired`,
`get_stats`, `clear_all`, `close`.

`MemoryDB` subclasses it with the legacy aliases `add_memory`, `search_memory`,
`get_memory_count`.

### 2.2 `DreamingEngine` — `core/memory/dreaming.py`

Memory consolidation on idle and on shutdown. Constructed via
`create_dreaming_engine(db, config)`.

```python
@dataclass
class DreamConfig:
    dream_on_shutdown: bool = True
    dream_on_idle: bool = True
    idle_threshold_minutes: int = 5
    age_threshold_hours: int = 24
    max_conversations_per_dream: int = 50   # lifespan overrides this to 10
    summary_model: str = "olivia-finetuned"
    summary_max_tokens: int = 200
    keep_raw_conversations_days: int = 7
    mark_as_dreamed: bool = True
    save_dream_reports: bool = True
    dream_reports_dir: str = "data/logs/dreams"
```

Cycle: trigger (idle detector or shutdown) → fetch un-dreamed conversations →
group by date → LLM summarisation → LLM fact extraction with hallucination
filtering → store into the summary and fact tiers → mark conversations dreamed →
optionally write a `DreamReport`.

**Filtering.** The Chroma `where` clause carries only `{"dreamed": {"$ne": True}}`.
The age threshold is applied in Python, deliberately: rows written before
`ts_epoch` existed have no numeric timestamp, and putting age in the where clause
excluded them silently. `_parse_timestamp()` prefers `ts_epoch`, falls back to the
ISO `timestamp`, and returns `None` rather than treating an undated row as "now".
`_get_conversations_fallback()` covers stores that reject metadata filters
outright.

**Hallucination filter.** `_HALLUCINATED_EXACT` (frozenset) and
`_HALLUCINATED_PATTERN` (one compiled alternation) both cover
`sister's birthday`, `march 15`, `example fact`, `placeholder`, `john doe`,
`jane doe`. `_is_hallucinated_fact()` checks both.

### 2.3 `HybridFactExtractor` — `core/memory/fact_extractor.py`

Constructed via `create_fact_extractor(db)`. Two stages:

1. **Regex, immediate.** `_QUICK_PATTERNS` — ten `(pattern, category, template)`
   triples covering name, age, location, work, spouse, pet, likes, dislikes,
   birthday and appointments, across the categories `personal`, `work`,
   `relationship`, `preference`, `schedule`. Hits are batch-deduplicated and
   written straight to the facts tier.
2. **LLM, background.** `LLMFactExtractor` runs a worker thread over a bounded
   queue; `queue_extraction(user_msg, ai_msg)` enqueues. Facts below
   `min_confidence` are dropped, the rest batch-deduplicated before storage.

```python
@dataclass
class FactExtractorConfig:
    model: str = "olivia-finetuned"
    fallback_model: str = "olivia-finetuned"
    max_queue_size: int = 100
    batch_delay_seconds: float = 1.0
    min_confidence: float = 0.7
    similarity_threshold: float = 0.3
```

`HybridFactExtractor` exposes `start()`, `stop()`, `extract()` and `get_stats()`;
the last feeds the `/health` entry. `extract_now()` — synchronous LLM extraction
that bypasses the queue — belongs to `LLMFactExtractor`, so callers reach it as
`extractor.llm_extractor.extract_now(...)`, the same path `routes/chat.py` uses
for `queue_extraction`.

Both systems are wired into the FastAPI lifespan and tracked on the container as
`container.dreaming` and `container.fact_extractor`.

---

## 3. core/speech — STT and TTS

### 3.1 `core/speech/stt.py`

Imports `sounddevice` at module scope. On Linux, install `libportaudio2` or the
whole test suite fails to collect.

**`_get_silero_vad()`** — thread-safe module-level singleton. The model loads on
CPU from the `silero_vad` wheel, so no network access is needed. One instance is
shared process-wide, including by `/ws/voice`.

**`STTEngine(model_size="small.en", device="cuda", compute_type="float16")`** —
faster-whisper wrapper, `sample_rate = 16000`.
`load_model(warmup=True)` loads the `WhisperModel` and, on CUDA, runs
`_warmup_model()` over one second of silence.

> **`beam_size=5` always.** `transcribe_audio()` and `_warmup_model()` must use
> the same beam size; different beam sizes compile different CUDA kernels, so a
> mismatched warmup warms the wrong path.

`transcribe_audio()` coerces to float32 and divides by 32768 if the input looks
like int16 range. `list_microphones()` enumerates input devices.

**`PushToTalkSTT`** — `start_recording()` / `stop_recording() -> str`. The buffer
is a `deque(maxlen=MAX_BUFFER_CHUNKS)` with `MAX_BUFFER_CHUNKS = 300`
(30 s at 16 kHz in 100 ms chunks).

**`ContinuousSTT(stt_engine, vad_threshold=0.5, silence_duration=0.4, min_speech_duration=0.3)`** —
always-on listening driven by Silero VAD, not raw amplitude. The mic stream runs
at 100 ms blocks. Each block first passes a cheap amplitude pre-filter
(`_amp_threshold = 0.001`, raised to `TTS_ACTIVE_THRESHOLD = 0.01` while TTS is
active) so obvious silence never reaches the model; surviving blocks are scored by
Silero and compared against the VAD threshold, which is raised by 0.2 (capped at
0.9) during TTS so residual echo cannot self-trigger. Completed utterances go to a
transcription worker thread. Callbacks: `on_speech_start`, `on_speech_end`.

`BASE_THRESHOLD = 0.005` survives as a class constant from the amplitude-only
design and is no longer consulted on the listening path.

**`HybridSTT`** — one object owning both a `PushToTalkSTT` and a `ContinuousSTT`,
with `mode` in `{"ptt", "continuous"}`. `set_mode`, `set_speech_callback`,
`set_speech_start_callback`, `set_tts_active`, `start_recording`,
`stop_recording`, `start_continuous`, `stop_continuous`, `stop`.

### 3.2 `core/speech/tts.py`

**`ChatterBoxConfig`** — the fields that matter:

```python
device                    "cuda"
voice_reference           "assets/voice/reference.wav"
sample_rate               24000        # replaced by the model's own sr on load
chunk_size                50
exaggeration              0.5
cfg_weight                0.5
enable_post_processing    True
crossfade_ms              10
audio_callback            None         # set → chunks go to the callback, not the speaker
use_torch_compile         True
compile_mode              "reduce-overhead"
enable_inference_mode     True
enable_cudnn_benchmark    True
enable_tf32               True
adaptive_chunking         True
first_chunk_tokens        30
subsequent_chunk_tokens   50
enable_metrics            True
log_metrics               False
memory_cleanup_interval   50
```

**`ChatterBoxEngine`** — `load_model()` enables the CUDA options, loads
`ChatterboxTTS.from_pretrained()`, adopts the model's sample rate, applies
`torch.compile()`, validates the voice reference, and warms up.

- `_apply_torch_compile()` compiles the `t3.inference` and `s3gen.mel2wav.inference`
  sub-components rather than the whole model, sets
  `torch._dynamo.config.suppress_errors = True` so a missing MSVC toolchain falls
  back to eager, and downgrades `reduce-overhead` to `default` when more than 75 %
  of VRAM is already reserved. Compilation failure sets `_compiled = False` and is
  non-fatal.
- `_run_warmup()` runs one non-streaming generation, and additionally warms the
  streaming path only when compilation actually succeeded.
- `_setup_voice_reference()` raises `FileNotFoundError` if the wav is missing.

Synthesis: `speak()` (non-blocking, one worker thread), `speak_blocking()`,
`synthesize_to_numpy(text) -> (np.ndarray, int)` for callers that want samples
without playback, `stop()` for barge-in, `is_speaking()`, `close()`.

`_generate_streaming()` iterates `model.generate_stream()`, records TTFB on the
first chunk, and switches from `first_chunk_tokens` to `subsequent_chunk_tokens`
after chunk 0. It checks the stop flag every chunk.

**`AudioPlayer`** — bounded `queue.Queue(maxsize=100)` feeding a daemon thread. In
callback mode it invokes the configured callback; in speaker mode it uses
`sounddevice`. `stop()` only touches `sd.stop()` in speaker mode, so a
callback-mode player never disturbs the global device. A `None` sentinel ends the
loop; `finish()` drains, `stop()` discards.

**`TTSMetrics`** — `ttfb_ms`, `total_generation_ms`, `audio_duration_s`, `rtf`,
`chunks_generated`, `model_inference_ms`, `preprocessing_ms`, `text_length`,
`timestamp`. Retrieved with `get_metrics()`.

**CUDA reclaim.** `_cleanup_cuda_memory()` is *not* unconditional. Every
`memory_cleanup_interval` generations the engine probes VRAM and only calls
`empty_cache()` + `synchronize()` when more than 80 % is reserved; if the probe
raises, the cleanup is skipped and logged, because a stall on the latency path is
worse than a missed reclaim. `close()` drops the model reference *before*
reclaiming — `empty_cache()` frees nothing that is still referenced.

**`TTSEngine`** subclasses `ChatterBoxEngine` with a legacy keyword signature;
`service_host`, `service_port`, `stream_mode` and `reference_text` are accepted
and ignored.

---

## 4. text — sentence buffer and TTS sanitizer

### `text/sentence_buffer.py`

`SentenceBuffer.add(tok)` is a generator yielding complete sentences; `flush()`
returns whatever is left; `clear()` discards; `pending` exposes the raw buffer.

```python
@dataclass
class SentenceBufferConfig:
    # 28 entries: Dr., Mr., e.g., U.S., p.m., Ph.D., …
    abbreviations: tuple = field(default_factory=lambda: ABBREVIATIONS)
    min_length: int = 1        # characters — single-word answers are allowed through
    max_length: int = 500      # characters — force-flush threshold for run-on text
```

Both bounds are **characters, not words**.

Sentence ends match `(?<![A-Z])(?<!\d)([.!?]+)(?=\s|$)`. A candidate is rejected as
a false positive when it ends in a known abbreviation, ends in a URL, ends in
`digit.`, or ends in a lone lowercase letter plus period (the `3 p.` inside
`3 p.m.`). Newlines split immediately.

Two subtleties worth preserving:

- `_extract_sentences()` advances a `scan` cursor past a rejected candidate rather
  than restarting at 0. Restarting re-finds the same false positive forever, so a
  leading `"Dr."` would block every genuine sentence end behind it.
- `add()` re-checks the length backstop *after* extraction. Once `_has_terminator`
  is true the early force-flush branch is unreachable, so a buffer whose only
  terminators are false positives would otherwise grow without bound.

`_force_flush()` finds all `, ; : - --` split points in one `finditer()` pass and
splits at the last one past the midpoint, falling back to flushing everything.

### `text/tts_sanitizer.py`

`sanitize_for_tts(text)` strips, in order: `[MEMORY]` lines, markdown `#` headers,
`*asterisk actions*`, `:emoji_codes:`, `[BRACKET_TAGS]`, then collapses runs of
whitespace. Both live paths call it on every sentence before synthesis.

---

## 5. audio — playback, processing, conversion

- **`audio/output.py`** — `AudioOutput`, one persistent `sounddevice.OutputStream`
  fed from a ring buffer in the audio callback, so per-sentence playback does not
  reopen the device. Methods `write()`, `flush()`, `wait_drained(timeout)`,
  `maybe_close_idle()`, `close()`, plus the `pending_samples` **property**
  (queued samples not yet handed to the device). Process-wide accessors
  `get_audio_output(sample_rate)` and `close_audio_output()`; the lifespan calls
  the latter on shutdown.
- **`audio/processing.py`** — `AudioQualityConfig`, `ReferenceAudioValidator`
  (validate and preprocess a voice-clone reference), `OutputAudioProcessor`
  (crossfade between streaming chunks).
- **`audio/convert.py`** — `encode_audio_to_base64`, `decode_base64_to_audio`,
  `bytes_to_numpy_audio`, `numpy_audio_to_float`.

---

## 6. api — app, container, routes, services

### 6.1 `api/app.py`

Module import configures logging (console plus a 10 MB × 3 rotating file at
`data/logs/olivia.log`) and constructs `cfg = APIConfig()`.

The `lifespan` phases, the shutdown order, and what each phase owns are described
in ARCHITECTURE.md. Two details that only matter at this level:

- `_memory_maintenance_loop()` calls `prune_expired()` immediately and then every
  24 h. Without it `prune_expired()` is never called and the conversation and
  summary tiers grow forever.
- Task handles for the lazy loads and the maintenance loop are kept at module
  scope. `asyncio` holds only weak references; a bare `create_task()` can be
  collected mid-flight.

Middleware **registration** order is `CORSMiddleware` (origins from `APIConfig`),
then `LoggingMiddleware`, then `ErrorHandlingMiddleware`. Starlette wraps in
reverse, so at request time the nesting is the other way round:
`ErrorHandlingMiddleware` is outermost and sees exceptions escaping the other
two, with CORS innermost. `get_startup_time()` is what `/health` reads for
uptime.

### 6.2 `api/container.py`

`ServiceContainer` is a dataclass with the fields `llm`, `memory`, `stt`, `tts`,
`state`, `dreaming`, `fact_extractor`, all `Optional`. It supports attribute
access plus `get()`, `__getitem__`, `__setitem__`, `__contains__` and `clear()`
for older dict-style call sites. `is_critical_ready()` is true when LLM and memory
are both initialised. `get_container()` returns the singleton;
`reset_container()` exists for tests only.

### 6.3 `api/dependencies.py`

`get_llm_service`, `get_memory_service`, `get_stt_service`, `get_tts_service`,
`get_state_manager` each raise `HTTPException(503)` when the service is absent,
and are exported as the annotated aliases `LLMServiceDep`, `MemoryServiceDep`,
`STTServiceDep`, `TTSServiceDep`, `StateManagerDep`. `get_service(name)` returns
`None` instead of raising, for optional lookups like TTS on the chat path.
`services` is a `_ServicesProxy` retained for dict-style access.

### 6.4 Routes

**`routes/health.py`** — `/health/live` returns `{"status": "alive"}`. `/health`
gathers the four service checks in parallel, each wrapped in a 2 s timeout that
degrades to `status="timeout"` rather than hanging the endpoint. An LLM failure
makes the overall status `unhealthy`; anything else makes it `degraded`. The
response also carries the state manager's session count, the dreaming and fact
extractor entries when present, uptime, and `latency` — the rolling windows from
`get_metrics().averages()`.

**`routes/chat.py`** — prefix `/api`.
`DELETE /history` clears LLM history. `POST /chat` takes a `ChatRequest`
(`message` ≤ 10 000 chars, `context`, `stream=True`, `temperature` 0–2,
`max_tokens` > 0).

`_fetch_memory_context()` skips messages of 6 words or fewer (greetings) and hard
-caps the lookup at `_MEMORY_FETCH_TIMEOUT = 1.5 s`; on timeout the turn proceeds
with no memory context rather than stalling. Fire-and-forget work goes through
`_create_bg_task()`, which keeps a strong reference in a module-level set until
completion — otherwise memory writes can vanish when the task is collected.

The SSE generator streams tokens as
`data: {"token": ..., "done": false}` using pre-built templates
(`_JSON_TOKEN_TEMPLATE`, `_JSON_DONE`, `_JSON_ERROR_TEMPLATE`), feeds completed
sentences into the session TTS queue, emits `done` immediately after the last
token without waiting for playback, and queues conversation storage plus LLM fact
extraction in the background. Response headers set `Cache-Control: no-cache` and
`X-Accel-Buffering: no`.

**`routes/voice.py`** — the `/ws/voice` protocol is documented in the module
docstring and summarised in ARCHITECTURE.md. Constants:

```python
SAMPLE_RATE              16000
CHUNK_SAMPLES            512     # Silero VAD v5 window size at 16 kHz
SILENCE_END_S            0.5     # documented default; live value from RuntimeSettings
MIN_SPEECH_S             0.3     # shorter bursts are discarded
BARGE_IN_CONFIRM_CHUNKS  5       # documented default; live value from RuntimeSettings
MAX_UTTERANCE_S          30.0
```

`VoiceSession` accumulates inbound PCM and slices it into exactly 512-sample
chunks before scoring, runs the VAD in an executor, and tracks `_last_voiced_at`
as the `speech_end` origin. `_end_utterance()` builds the `TurnTimer`, marks
`speech_end` and `endpoint_decided` before resetting capture, and records
`endpoint_ms`. `_respond()` runs STT → memory → LLM → per-sentence TTS, sending
`audio_start`, binary int16 frames and `audio_end`; it commits the turn row in a
`finally` block so a turn killed by an error or a barge-in still produces a row,
with `peak_vram_mb` and the active `silence_end_s` attached.

Memory retrieval on this path uses the same `_fetch_memory_context()` as HTTP.
Before that was true the voice path stored every conversation and read none of
them back — the flagship interaction was the one with no recall.

**`routes/memory.py`** — prefix `/api/memory`. `GET ""` browses or searches one of
`facts`/`conversations`/`summaries` (`?type=`, `?query=` ≤ 500 chars,
`?n_results=` 1–100), returning `MemoryEntry` objects (`id`, `document`,
`metadata`, `type`). `POST ""` stores a fact (`fact` 1–2000 chars, `category`
≤ 50) and returns 201 with the new id. `DELETE "/{entry_id}"` returns 404 when the
id is unknown. `GET "/stats"` returns the collection counts plus `db_size_bytes`.

**`routes/settings.py`** — prefix `/api/settings`. `GET ""` returns the current
`RuntimeSettings`. `PUT ""` takes a `SettingsUpdate` where every field is
optional, merges it (`exclude_none=True`), persists, and returns the new settings;
a range violation returns 422. After a successful update the new
`tts_exaggeration` and `tts_cfg_weight` are pushed onto the live ChatterBox
config. The verb is PUT with PATCH-merge semantics — `tools/sweep.py --set` relies
on this.

### 6.5 Services

`api/services/` adapts the engines to async and owns process-wide resources.

- **`llm.py`** — `LLMService` wraps `ConversationManager`; `initialize()`,
  `chat_stream()`, `clear_history()`, `update_system_prompt()`, `health_check()`,
  `is_initialized()`, `cleanup()`.
- **`memory.py`** — `MemoryService` wraps `SmartMemoryDB` on a thread pool.
  Surface: `get_relevant_context`, `add_conversation`, `add_fact`,
  `browse_memory`, `delete_entry`, `query_memory`, `get_stats`, `db_size_bytes`,
  `prune_expired`, `health_check`.

  Most calls route through `_run_timeout()`, which runs the blocking function in
  an executor under `asyncio.wait_for` and raises `MemoryServiceError` on
  expiry (`prune_expired` gets 60 s for its full-collection scan; `health_check`
  its own shorter budget). **Two do not:** `query_memory()` and `get_stats()`
  call `run_in_executor` directly with no timeout, so a hung Chroma call there
  has nothing to cut it short. Worth knowing before assuming the timeout is
  uniform. The raw DB is
  `_db`, which is what the dreaming engine and fact extractor are constructed
  against.
- **`stt.py`** — `STTService`; `transcribe_numpy()` is what the voice path calls.
  Selects its engine by `backend` (`whisper` → `STTEngine`, `parakeet` →
  `core/speech/stt_parakeet.py::ParakeetEngine`) via `_build_engine()`; the
  timeout and error wrapping are identical for both.
- **`tts.py`** — `TTSService` builds a `ChatterBoxConfig` from `APIConfig` values
  and runs every GPU call on a **single-worker** module-level executor
  (`_gpu_exec`) behind an `asyncio.Semaphore(2)`. That serialises TTS against TTS
  only; Ollama is a separate process over HTTP, so no Python lock spans the two.
  Surface: `synthesize()` (bytes), `synthesize_f32()` (numpy),
  `synthesize_stream()` (async generator over an `asyncio.Queue`, but see below),
  `play_audio()`,
  `play_f32()`, `speak()`, `stop()`, `cleanup()`, `health_check()`,
  `is_initialized()`, `get_status()`. Module functions `get_session_tts_queue()`,
  `get_active_tts_queue()`, `set_active_tts_queue()` and `barge_in()` manage the
  session-scoped queue the SSE path uses.

  `synthesize_f32()` accumulates every chunk and returns only at the end, so
  first-audio is gated on whole-sentence synthesis.

  `synthesize_stream()` **is not the fix**, despite the name and the queue. Its
  `_synth()` calls `synthesize_to_numpy(text)`, waits for the complete sentence,
  and then hands the whole finished array to the callback as a single chunk — the
  generator yields once. The only genuinely incremental primitive is
  `ChatterBoxEngine._generate_streaming()` (`core/speech/tts.py:507`), which
  iterates `model.generate_stream()` and emits per chunk. Nothing above the
  engine layer uses it; wiring it up is the Sprint 2 work.
- **`tts_queue.py`** — `SentenceTTSQueue`, two overlapped stages:
  `sentence queue → synth worker → audio queue → playback worker`.

  ```python
  @dataclass
  class TTSQueueConfig:
      max_sent_q: int = 20
      max_audio_q: int = 5
      synth_timeout: float = 20.0   # plus 0.3 s per word
      playback_timeout: float = 60.0
  ```

  A `None` sentinel flows through both stages for orderly end-of-input
  (`finish()`); `stop()` cancels the workers and discards pending work. The synth
  worker records `tts_ttfb_ms`. Also usable as an async context manager.
- **`settings.py`** — `RuntimeSettings`, `SettingsService` (thread-safe load /
  merge / persist to `data/settings.json`), `get_settings_service()`,
  `reset_settings_service()`.
- **`state.py`** — `StateManager`; per-session state, `get_active_sessions()`,
  `get_all_session_ids()`, `cleanup_session()`.

### 6.6 Models

`models/chat.py` — `ChatRequest`, `ChatResponse`.
`models/common.py` — `ServiceHealth` (`name`, `status`, `message`) and
`HealthCheck` (`status`, `services`, `uptime_seconds`, optional `latency` mapping
stage → `{avg_ms, p95_ms, n}`).

---

## 7. client and ui

### `client/`

- **`api_client.py`** — `OliviaAPIClient(base_url="http://localhost:8000")`:
  `check_connection()`, `get_health()`, `send_message_stream()`,
  `send_message()`, `clear_history()`, `get_settings()`, `update_settings()`
  (issues `PUT`), `close()`.
- **`voice_client.py`** — `VoiceClient(url, on_event)` captures the mic at 16 kHz
  and drives `/ws/voice`: a sender task streams PCM, a receiver task dispatches
  control events to the callback and plays inbound binary audio.
- **`console.py`** — terminal client; `run()` is the `olivia-console` entry point.

### `ui/`

Flet desktop app. `main.py` is the entry point, `app.py` holds `OliviaApp`.

Window: 1000×800, minimum 800×600, dark theme applied from `theme.py`. Layout is
a single `Column` of header, chat area and input bar; the header row is
`StatusIndicator`, spacer, title column, settings button, and the input bar is
mic button, input field, send button.

`OliviaApp` checks `/health` on start, sends a warm-up greeting, streams tokens
into the chat display, and drives a `/ws/voice` session from the mic button.
`_on_voice_event()` maps control events onto UI state. The settings dialog is
seeded from `GET /api/settings` and writes back with `PUT`. The window close
handler stops the voice client and closes the API client.

**`theme.py`** — frozen dataclasses `ColorPalette` (Discord-style dark surfaces
`#1E1F22`…`#404249`, purple accents `#8B5CF6`/`#A78BFA`/`#7C3AED`, status colours,
borders, mic states), `Typography` (Segoe UI Variable, 48→10 px scale),
`Spacing` (8 px grid), `Radius`, `Animation` (100/150/250/350/500 ms,
`PULSE_CYCLE` 2000 ms, hover 1.03, press 0.97), `Dimensions`,
`GlassmorphismStyle`. `Theme` aggregates them; `Theme.apply_to_page()` sets dark
mode, the Material 3 theme seeded on the accent, and the base background.

**`components/`** — `status_indicator.py`, `chat_display.py`,
`animated_button.py` (`AnimatedIconButton`, `AnimatedSendButton`,
`AnimatedInputContainer`), `settings_dialog.py`. `animations.py` holds shared
helpers; `state.py` holds `StateManager` for UI state.

---

## 8. settings — startup config and persona

### `settings/api.py`

`APIConfig(BaseSettings)` reads `.env`, is case-sensitive, and ignores unknown
keys. Fields: `HF_TOKEN`, `HOST` (`127.0.0.1`), `PORT` (8000), `CORS_ORIGINS`
(localhost/127.0.0.1 on 3000 and 5173), `CORS_ALLOW_CREDENTIALS`,
`CORS_ALLOW_METHODS`, `CORS_ALLOW_HEADERS`, `LOG_LEVEL`, `OLLAMA_HOST`,
`OLLAMA_MODEL`, `STT_BACKEND`, `STT_MODEL_SIZE`, `STT_DEVICE`, `STT_COMPUTE_TYPE`, `TTS_DEVICE`,
`TTS_VOICE_REFERENCE`, `TTS_CFG_WEIGHT`, `TTS_EXAGGERATION`, `MEMORY_PERSIST_DIR`.

Validators reject an out-of-range port, an unknown log level, an `OLLAMA_HOST`
without a scheme (and strip its trailing slash), a device outside
`{cuda, cpu, auto}`, a compute type outside
`{float16, float32, int8, int8_float16}`, an STT backend outside
`{whisper, parakeet}`, an STT model outside the eleven Whisper
sizes, and TTS weights outside 0.0–1.0. `get_api_config()` is
`lru_cache`-wrapped. `STT_MODEL_SIZE` and `STT_COMPUTE_TYPE` apply to the
whisper backend only.

Note `.env.example` documents further `TTS_*` and `OLLAMA_*` tuning variables that
`APIConfig` does not model; the Ollama ones are consumed by the Ollama server
itself, and `__main__.py` sets `OLLAMA_FLASH_ATTENTION`, `OLLAMA_KV_CACHE_TYPE`,
`OLLAMA_KEEP_ALIVE` and `OLLAMA_MAX_LOADED_MODELS` defaults before launching.

### `settings/character.py`

`Config(config_path="config/character.yaml")` loads the persona, deep-merges it
over built-in defaults, and exposes `get(key, default)` and `get_system_prompt()`
(explicit prompt, else `system_prompt_template` from the YAML, else the default).
`get_config()` and `reload_config()` are the module accessors; the lifespan calls
`get_config()` and passes `get_system_prompt()` into `LLMService`.

**`config/character.yaml` is gitignored.** The repo ships
`config/character.template.yaml`, which is the file to read for the schema:
`model`, `voice_reference`, `identity`, `personality` (core and situational
traits, values, dislikes), `speaking_style` (tone, formality, verbosity,
characteristics, sentence style, greetings, acknowledgments, farewells),
`forbidden` (phrases, elements, patterns), `emotional_responses`, `conversation`,
`quirks`, `voice`, `system_prompt_template`, `metadata`, and a `tts` block.

Two things to know about that template: the `forbidden` list is the persona
contract the personality gate scores against (no emojis, no kaomoji, no asterisk
actions, no corporate AI phrasing), and the `tts` block is **descriptive** — the
running TTS engine is configured from `APIConfig` env vars and
`PUT /api/settings`, not from the YAML.

---

## 9. observability — metrics vocabulary

`observability/metrics.py` is the single vocabulary shared by `/health`, the
per-turn log, `tools/bench.py` and `tools/sweep.py`.

**`STAGES`** — rolling windows, 50 samples each:

```
endpoint_ms         last voiced frame → utterance finalised (the VAD silence window)
stt_ms              speech end → transcript
memory_ms           speech end → memory context retrieved
llm_ttft_ms         request → first token
llm_total_ms        request → last token
first_sentence_ms   speech end → first sentence leaves the buffer
tts_ttfb_ms         sentence queued → first audio chunk
voice_to_voice_ms   user speech end → first audio to client
```

`LatencyMetrics.record()` **warns** on an undeclared stage rather than dropping it
silently, and `averages()` returns mean, p95 and n per stage that has data.
`get_metrics()` is the process-wide singleton.

**`TURN_MARKS`** — eight per-turn marks in pipeline order: `speech_end`,
`endpoint_decided`, `stt_done`, `context_done`, `llm_first_token`,
`first_sentence`, `tts_first_audio`, `playback_start`.

`TurnTimer` collects marks unconditionally and writes one JSONL row per turn only
when the env var `OLIVIA_LATENCY_LOG` names a file, so normal runs and the test
suite do not accumulate a log as a side effect. `mark()` returns the timestamp it
recorded, so a caller can derive a rolling-window sample from the same reading.
`row()` reports every mark in milliseconds after `speech_end`; when that mark is
missing — an utterance cut off by `MAX_UTTERANCE_S` has no silence window — it
rebases onto the earliest mark and names the base in the row rather than rebasing
silently.

`peak_vram_mb()` and `reset_peak_vram()` wrap the CUDA peak-allocation counter;
the voice path resets per turn and attaches the peak to the row.

`observability/logger.py` provides `get_logger(name)`. Several `core` modules
import it defensively and fall back to `logging.getLogger`.

---

## 10. experimental

`experimental/wakeword.py` — `WakeWordConfig`, `EnhancedWakeWordDetector`,
`OliviaWakeWord`, `WakeWordTrainingGenerator`, plus `get_wake_detector()`,
`create_wake_detector()` and `is_wake_available()`. Nothing under `src/`, `tests/`
or `tools/` imports it; it is not on any live path. The `wake_word_enabled`
runtime setting is a client preference toggle, not a wiring switch.

---

## 11. VRAM budget

The resident set:

| Component | Approx. VRAM |
|---|---|
| Ollama, 8B Q4 | ~6 GB |
| ChatterBox | ~2 GB |
| Whisper `small.en` | ~1 GB |
| ChromaDB embeddings | ~0.5 GB |

**Primary machine: RTX 4080 SUPER desktop, 16 GB** (sm_89), as of 2 August 2026 —
`REV3_CORRECTIONS.md` §F. Roughly 9.5 GB resident against 16 GB leaves real
headroom, so TTS residency is a latency and efficiency question rather than a
structural one.

**Secondary target: RTX 5060 Laptop, 7.96 GB** — the machine Sprint 0 and
`REV3_CORRECTIONS.md` §A ran on. There, Ollama plus ChatterBox alone consumes the
whole budget before STT and embeddings are counted. Feasibility notes written
against 8 GB stay valid for that target; do not read them as constraints on the
desktop.

The VRAM machinery in the code is unconditional and useful on both:
`_apply_torch_compile()` downgrades its compile mode above 75 % reserved,
`_finalize_metrics()` reclaims only above 80 % reserved, and `peak_vram_mb` is
attached to every turn row. That last one is also how a cross-machine comparison
gets caught — see the benchmark note in §12.

---

## 12. Gates that fail builds

- **BLE001** — blind `except Exception` is banned outside the
  `pyproject.toml` per-file-ignores allowlist, which is a draining debt list:
  delete entries, never add one. A genuinely necessary broad handler logs at
  WARNING with the exception type and carries `# noqa: BLE001` with a reason.
- **Stage names** — every `get_metrics().record("x_ms", …)` needs `"x_ms"` in
  `STAGES`, every `turn.mark("x")` needs membership in `TURN_MARKS`.
  `tests/unit/test_metrics.py` greps `src/` for the literals, so use string
  literals at the call site.
- **Coverage ratchet** — `fail_under = 40`; only ever raised.
- **`--strict-markers`** — a new pytest marker must be registered in `pytest.ini`
  or collection fails. Registered: `unit`, `integration`, `slow`, `smoke`, `api`,
  `benchmark`, `gpu`, `personality`, `memory`, `ui`, `error`.
- **`requirements-ci.txt` freshness** — generated by
  `tools/gen_ci_constraints.py`. `--check` is the first *project* step in CI,
  fourth overall, after checkout, setup-python and the PortAudio install, and
  before dependencies are installed. Never hand-edit the file.
- **Benchmark regression** — CI compares the two newest JSONs in
  `benchmarks/results/` and fails on a >10 % regression
  (`tools/bench_compare.py`). The committed history is **laptop** data from
  Sprint 0 (`REV3_CORRECTIONS.md` §A/§F); the primary machine is now the desktop.
  A desktop run diffed against that history reports a hardware change as if it
  were a code change, in either direction. Label results with the machine that
  produced them and do not let the gate cross that boundary.
- **D-rules (Google docstrings)** — enforced on `src/`; `tests/`, `tools/` and
  `run_*` are exempt.
- **Personality gate** — `tests/personality/test_consistency_gate.py`, marked
  `gpu` and `slow`, dev machine only. `CONSISTENCY_TARGET = 95.0` is not tunable.
  It drives `tools/evaluate_personality.py` (50 prompts across seven categories,
  a `FORBIDDEN_PHRASES` list plus emoji and asterisk-action checks) and makes
  three assertions: consistency ≥ 95 %, zero forbidden-phrase hits, and at least
  40 prompts actually scored — a sweep that silently scored nothing would
  otherwise pass the first two.

`tools/model_engineering/convert_hf_to_gguf.py` is vendored from llama.cpp and
excluded from ruff.

---

## 13. Known rough edges

Recorded so they are not rediscovered. Parked deliberately, not overlooked.

- **C1** — `ContinuousSTT` feeds 1600-sample (100 ms) blocks to a Silero VAD that
  operates on 512-sample windows. `/ws/voice` slices correctly; the standalone
  continuous path does not. Parked for Sprint 3 §7.0.
- **C6** — the wake-word detector mixes float32 and int16 assumptions. Parked with
  C1.
- **`reset_states()` is called nowhere.** The Silero LSTM state persists across
  utterances, and one process-wide model instance is shared across every session
  (`core/speech/stt.py`, `api/routes/voice.py`). Parked with C1.
- **`core/speech/__init__.py` imports modules that do not exist** —
  `.chatterbox_tts` and `.audio_processing`. Both imports sit inside
  `try/except ImportError`, so `CHATTERBOX_AVAILABLE` and
  `AUDIO_PROCESSING_AVAILABLE` are permanently `False` and the names in those two
  groups — `TTSEngine`, `ChatterBoxEngine`, `ChatterBoxConfig`,
  `AudioQualityConfig`, `ReferenceAudioValidator`, `OutputAudioProcessor` — are
  all `None`. The third group is fine: `.stt` resolves, so `STTEngine`,
  `HybridSTT` and `STT_AVAILABLE = True` work as written. Nothing on a live path
  depends on the broken groups — `api/services/tts.py` imports
  `olivia.core.speech.tts` directly — so this is dead re-export surface rather
  than a runtime failure.
- **TTS post-processing never runs.** `core/speech/tts.py` imports
  `AudioQualityConfig`, `ReferenceAudioValidator` and `OutputAudioProcessor` from
  `.audio_processing`, but those classes live in `olivia/audio/processing.py`
  after the restructure. Both import attempts fail, the handlers log and continue,
  so reference preprocessing and inter-chunk crossfade are silently skipped and
  `crossfade_ms` / `preprocess_reference` have no effect.
- **Voice path TTS blocks the token loop.** `await speak(sentence)` in
  `routes/voice.py` costs LLM/TTS overlap for sentences 2..N, and
  `synthesize_f32()` gates first-audio on whole-sentence synthesis. `SentenceTTSQueue`
  already exists for the first half. The second half has no ready-made fix above
  the engine layer: `synthesize_stream()` looks like one but resolves the whole
  sentence before yielding, so only
  `ChatterBoxEngine._generate_streaming()` is genuinely incremental. Both are
  Sprint 2 items.

---

*Audited line-by-line against the code on 2026-08-02.*
