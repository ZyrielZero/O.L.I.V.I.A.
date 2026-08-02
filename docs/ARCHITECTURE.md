# O.L.I.V.I.A. Architecture

Structure and data flow. For module-level detail (classes, constants, contracts)
see [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md). For the roadmap see
[MASTER_PLAN.md](MASTER_PLAN.md); for what each sprint concluded see
[SPRINT_LOG.md](SPRINT_LOG.md) and [REV3_CORRECTIONS.md](REV3_CORRECTIONS.md).

## Overview

O.L.I.V.I.A. is a fully-local voice assistant. Everything runs on the machine:
Silero VAD → faster-whisper STT → ChromaDB memory → Ollama LLM → ChatterBox TTS.
There is no web search, telemetry, or external network dependency beyond the
local Ollama server.

The split is backend/frontend:

- **Backend** — FastAPI app exposing REST, SSE and a WebSocket voice endpoint.
- **Frontend** — Flet desktop UI, plus a terminal client.

Audio capture and playback for `/ws/voice` happen **client-side**: the server
never touches the microphone or speaker for a WebSocket session, so the backend
could run on a different machine than the mic.

Python is **3.11 only** (`requires-python = ">=3.11,<3.12"`).

### Hardware

The primary machine for development and runtime is an **RTX 4080 SUPER desktop,
16 GB** (sm_89), as of 2 August 2026 — see `REV3_CORRECTIONS.md` §F. The resident
set (Ollama ~6 GB, ChatterBox ~2 GB, Whisper ~1 GB, embeddings ~0.5 GB) fits with
headroom there.

**Sprint 0 ran on a different machine.** Every measurement it committed — the
bench JSON in `benchmarks/results/`, the `peak_vram_mb` samples, the §4.3 latency
marks — came from an **RTX 5060 Laptop, ~8 GB** (`REV3_CORRECTIONS.md` §A), and
those numbers are laptop numbers. Label desktop results as desktop results, and
never diff a desktop run against a laptop run: a machine change is not a code
change, and the regression gate cannot tell the difference. The laptop remains a
secondary target, so 8 GB feasibility notes stay where they exist.

## System architecture

```
┌──────────────────────────────────────────────┐
│  Flet desktop UI      src/olivia/ui/         │
│  Terminal client      src/olivia/client/     │
│  - streaming chat, mic capture, playback     │
└───────────────┬──────────────────────────────┘
                │ HTTP + SSE + WebSocket
┌───────────────┴──────────────────────────────┐
│  FastAPI backend      src/olivia/api/        │
│  - app.py lifespan (two-phase startup)       │
│  - container.py service container (DI)       │
│  - routes/  chat, voice, memory, settings,   │
│             health                           │
│  - services/ llm, memory, stt, tts,          │
│              tts_queue, settings, state      │
└───────────────┬──────────────────────────────┘
                │
┌───────────────┴──────────────────────────────┐
│  Engines              src/olivia/core/       │
│  - llm/ollama_client.py    Ollama HTTP       │
│  - speech/stt.py           faster-whisper    │
│  - speech/tts.py           ChatterBox        │
│  - memory/                 ChromaDB, dreaming│
│                            fact extraction   │
└──────────────────────────────────────────────┘
        supported by  audio/  text/  settings/  observability/
```

## Running

```bash
python run_olivia.py     # FastAPI backend (uvicorn :8000) + Flet UI
python run_console.py    # terminal client
```

`run_olivia.py` and `run_console.py` are shims over the console scripts declared
in `pyproject.toml` (`olivia = olivia.__main__:main`,
`olivia-console = olivia.client.console:run`), so `python -m olivia` is
equivalent. Launcher flags: `--api-only`, `--ui-only`, `--no-reload`.

Interactive API docs: <http://localhost:8000/docs>.

## Directory structure

src-layout: the installable package is `olivia` under `src/olivia/`. Tests never
touch `sys.path` — the package is installed editable and imported as `olivia`.

```
olivia/
├── src/olivia/
│   ├── __main__.py            # unified launcher (`python -m olivia`)
│   ├── api/                   # FastAPI backend
│   │   ├── app.py             # app object + lifespan
│   │   ├── container.py       # ServiceContainer (typed DI singleton)
│   │   ├── dependencies.py    # FastAPI dependency providers + type aliases
│   │   ├── middleware.py      # LoggingMiddleware, ErrorHandlingMiddleware
│   │   ├── errors.py          # six flat service exception types
│   │   ├── protocols.py       # service interfaces
│   │   ├── models/            # chat.py, common.py — pydantic schemas
│   │   ├── routes/            # chat, voice, memory, settings, health
│   │   └── services/          # llm, memory, stt, tts, tts_queue,
│   │                          #   settings, state
│   ├── core/                  # engines; no dependency on api/ or ui/
│   │   ├── llm/ollama_client.py
│   │   ├── speech/stt.py      # faster-whisper + Silero VAD
│   │   ├── speech/stt_parakeet.py  # Parakeet TDT 0.6B v2 (onnx-asr, STT_BACKEND=parakeet)
│   │   ├── speech/tts.py      # ChatterBox
│   │   └── memory/            # smart_memory, dreaming, fact_extractor
│   ├── audio/                 # output.py (ring-buffered playback),
│   │                          #   processing.py (validation/crossfade),
│   │                          #   convert.py (PCM ↔ numpy)
│   ├── text/                  # sentence_buffer.py, tts_sanitizer.py
│   ├── client/                # api_client.py, voice_client.py, console.py
│   ├── ui/                    # Flet app: app.py, main.py, theme.py, state.py,
│   │                          #   animations.py, components/, assets/
│   ├── settings/              # api.py (env config), character.py (YAML persona)
│   ├── observability/         # logger.py, metrics.py
│   └── experimental/          # wakeword.py — imported by nothing
├── config/                    # Modelfile.template, character.template.yaml
├── tools/                     # bench, sweep, bench_compare, gen_ci_constraints,
│                              #   data generation, eval/, model_engineering/
├── benchmarks/results/        # committed benchmark history (bench.py schema)
├── tests/                     # unit, api, integration, benchmarks,
│                              #   personality, smoke, ui
├── docs/
├── data/                      # runtime: memory_db, logs, settings.json (gitignored)
└── run_olivia.py, run_console.py
```

**Layering rule:** dependencies point downward only.
`ui`/`client` → `api` → `core` → `audio`/`text`. `settings` and `observability`
are leaves anything may import. Nothing imports `ui`, and nothing outside
`experimental/` imports from it.

Private assets are gitignored by design and the repo ships templates only:
`config/character.yaml`, the voice reference wav, training data, `*.gguf`,
`data/settings.json`, `data/latency_log.jsonl`.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | API name, version, doc links |
| GET | `/health` | Per-service status, uptime, rolling latency windows |
| GET | `/health/live` | Liveness probe |
| POST | `/api/chat` | Chat; `stream=true` (default) returns SSE, else JSON |
| DELETE | `/api/history` | Clear LLM conversation history |
| GET | `/api/memory` | Browse or semantically search one tier (`?type=`, `?query=`, `?n_results=`) |
| POST | `/api/memory` | Manually store a fact (201) |
| DELETE | `/api/memory/{entry_id}` | Delete one entry |
| GET | `/api/memory/stats` | Collection counts + on-disk size |
| GET | `/api/settings` | Current runtime settings |
| PUT | `/api/settings` | Partial update with PATCH-merge semantics |
| WS | `/ws/voice` | Full-duplex voice pipeline |

The settings verb is **PUT**, not PATCH, even though the body is partial: omitted
fields keep their current values and out-of-range values return 422.

## Data flow

### Voice path (WebSocket `/ws/voice`)

```
client mic → 16 kHz mono s16le PCM frames → 512-sample chunks → Silero VAD
  → silence window (silence_end_s) expires → endpoint decision
  → faster-whisper STT → memory context → Ollama streaming
  → SentenceBuffer → per-sentence TTS → binary PCM frames → client playback
```

The client streams raw PCM up and receives JSON control events (`ready`,
`speech_start`, `transcript_final`, `token`, `audio_start`/`audio_end`, `done`,
`barge_in`, `error`, `pong`) interleaved with binary TTS audio frames.
`transcript_partial` is reserved in the protocol but never emitted —
faster-whisper is not a streaming decoder.

Barge-in is threshold-based: during playback the VAD threshold is raised and N
consecutive confident chunks (`barge_in_confirm_chunks`) are required before the
in-flight response is cancelled. Headphones are recommended; there is no acoustic
echo cancellation.

The **endpoint decision is the largest latency term**, and `speech_end` — the
last voiced frame, not the moment the silence window expired — is the timing
origin for the per-turn log.

### Text path (SSE `POST /api/chat`)

```
message → memory prefetch (skipped for ≤6 words, capped at 1.5 s)
  → Ollama streaming → SSE tokens to client
  → SentenceBuffer → SentenceTTSQueue → speaker
  → background: store conversation + queue LLM fact extraction
```

### Two live paths, both synthesise per sentence

- `api/routes/voice.py` synthesises **inside** the token loop
  (`await speak(sentence)`), which blocks the loop for sentences 2..N. Known
  Sprint 2 item.
- `api/routes/chat.py` hands sentences to `SentenceTTSQueue`
  (`api/services/tts_queue.py`), a two-stage overlapped synth/playback pipeline.
  The queue is session-scoped and owned by the service layer, so a client closing
  the SSE stream does not stop playback.
- `POST /api/chat` with `stream=false` is the only per-response path, and nothing
  in the app calls it.

### Startup and shutdown

The lifespan in `api/app.py` runs two phases:

1. **Blocking** — character config, then `LLMService` and `MemoryService` in
   parallel, then the state manager, then the dreaming engine (idle monitoring)
   and the hybrid fact extractor (background worker). A daily memory TTL pruning
   loop is scheduled, running once immediately.
2. **Background** — STT and TTS load as fire-and-forget tasks, so `/health`
   answers before the heavy models are resident.

Shutdown cancels the lazy-load and maintenance tasks, stops the fact extractor,
runs a final dreaming pass, then closes the audio device and cleans up TTS and
LLM in parallel. Note it calls the TTS queue's `stop()`, which cancels the
workers and **discards** anything still pending — it is not `finish()`, which
would drain, and nothing calls `finish()` at shutdown. Audio still queued when
the process exits is dropped.

## Configuration

Two separate systems:

- **Startup config** — `settings/api.py::APIConfig` (pydantic-settings, env vars,
  `.env`). Validated at construction. Defaults include `HOST=127.0.0.1`,
  `PORT=8000`, `OLLAMA_MODEL=olivia-finetuned`, `STT_MODEL_SIZE=small.en`,
  `MEMORY_PERSIST_DIR=data/memory_db`. Copy `.env.example` to `.env` to change.
- **Runtime settings** — `api/services/settings.py::RuntimeSettings`, persisted to
  gitignored `data/settings.json` and mutated via `PUT /api/settings`. Covers
  `vad_threshold`, `silence_end_s`, `barge_in_confirm_chunks`,
  `tts_exaggeration`, `tts_cfg_weight`, and the four client preference toggles.

The persona is separate again: copy `config/character.template.yaml` to
`config/character.yaml` (gitignored) and fill in your own character.
`settings/character.py` loads it and supplies the system prompt.

## Observability

`observability/metrics.py` holds one vocabulary used by `/health`, the per-turn
log, `tools/bench.py` and `tools/sweep.py`:

- `STAGES` — rolling windows (mean, p95, n) surfaced in the `/health` response.
- `TURN_MARKS` — per-turn stage marks written as one JSON row per turn, only when
  the env var `OLIVIA_LATENCY_LOG` names a file.

Recording an undeclared stage name is a build failure:
`tests/unit/test_metrics.py` greps `src/` for the literals and fails on anything
not in `STAGES`/`TURN_MARKS`.

## Development

```bash
pytest tests/ -m "not slow and not gpu"          # fast suite = what CI runs
ruff check src/ tests/ tools/ run_olivia.py run_console.py
python tools/bench.py --tag <tag>                # → benchmarks/results/ (GPU machine)
python tools/sweep.py --set 0.5                  # silence sweep (GPU machine)
```

`benchmarks/results/` (bench schema) and `benchmarks/baselines/` (sweep schema)
are separate on purpose: the CI regression gate compares the two newest results
JSONs and must not compare unlike things.

## Why this shape

- **Separation of concerns** — backend logic is testable without the UI.
- **Multiple frontends** — the same API serves the Flet app, the console client,
  or anything else that speaks HTTP.
- **Client-side audio** — `/ws/voice` carries the audio, so the backend can live
  on a GPU box while a client connects over the LAN.
- **One latency vocabulary** — the runtime view, the per-turn baseline and the
  per-commit history all use the same stage names.

## Troubleshooting

**Backend won't start**
- Is Ollama running? `ollama list`
- Is port 8000 free?
- Check `data/logs/olivia.log` — the lifespan logs each initialisation step.

**UI can't connect**
- Start the backend first; the Flet app polls `/health` on launch.
- Open <http://localhost:8000/health> in a browser.
- The client defaults to `http://localhost:8000`.

**Streaming not working**
```bash
curl -N -H "Content-Type: application/json" \
     -d '{"message":"test","stream":true}' \
     http://localhost:8000/api/chat
```
Expect `data: {"token": ..., "done": false}` lines followed by a `done` frame.

**Voice session fails to start**
- STT and TTS load in the background; `/health` reports them `down` until ready.
- The wav named by `TTS_VOICE_REFERENCE` must exist or TTS initialisation raises.
