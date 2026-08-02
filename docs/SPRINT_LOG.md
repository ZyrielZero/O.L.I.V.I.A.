# Sprint log

Running record of what each sprint concluded, so conclusions are not
rediscovered.

The plan of record is the Master Reference rev2, held locally and deliberately
unpublished — it carries personal context alongside the engineering plan. This
file and `docs/REV3_CORRECTIONS.md` are its public surface: everything a reader
of this repository needs in order to follow what is being built and why, without
the parts that are nobody else's business.

---

## Sprint 0 — Repair and Measure (25–27 Jul 2026)

### The two diagnostic questions, answered

Recorded here per §4.6, item 4, because the cost of rediscovering them is a day
each.

**Q1 — Does TTS wait for the full response, or synthesise per sentence?**

Per sentence, on both live paths. No code change needed; this was already true
in January.

- The WebSocket path (`api/routes/voice.py`) synthesises inside the token loop:
  `for sentence in sent_buf.add(tok): await speak(sentence)`.
- The SSE path pushes sentences to `SentenceTTSQueue` inside the token loop.
- The only per-response path is `POST /api/chat` with `stream=False`, which
  nothing in the app calls.

The serialisation that does exist — a module-level single-worker executor and a
semaphore of 2 — serialises TTS against TTS, never TTS against the LLM. Ollama
is a separate process over HTTP, so no Python lock can span the two.

Two things remain on the table for Sprint 2, in order of value:

1. `synthesize_f32()` (`api/services/tts.py:152`) iterates ChatterBox's
   streaming generator but accumulates every chunk and returns only at the end,
   so first-audio is gated on whole-sentence synthesis. The streaming primitive
   already exists next door — `synthesize_stream()` at `:220` yields through an
   `asyncio.Queue` — and the voice path simply doesn't use it. That is a
   smaller change than it looked.

   **Correction (2 Aug 2026, from the docs audit):** overstated.
   `synthesize_stream()` has streaming plumbing — the queue, a chunk callback —
   but its `_synth()` calls `synthesize_to_numpy(text)` and enqueues the
   finished sentence as a single chunk, so it gates first-audio on
   whole-sentence synthesis exactly like `synthesize_f32()`. The genuine
   incremental primitive is `ChatterBoxEngine._generate_streaming()` over
   `model.generate_stream()` (`core/speech/tts.py:507`), which nothing above
   the engine layer consumes. Sprint 2 item 1 is therefore service-layer work
   against the engine's streaming generator, not a call-site switch — larger
   than this log first concluded.
2. `await speak(sentence)` blocks the token loop for each synthesis, so LLM/TTS
   overlap is lost for sentences 2..N. Hand sentences to a `SentenceTTSQueue`
   the way the HTTP path already does.

**Q2 — Where does the time actually go?**

Into the endpoint decision, before any stage that was instrumented.
`silence_end_s` defaults to 0.5 s and applies to every turn. It is not a
constant: it is a pydantic-validated runtime setting with a 0.2 s floor,
persisted to `data/settings.json`, so roughly 300 ms is recoverable with a
settings call and no code change.

That does not make Sprint 3 redundant. At 0.2 s you are cut off on every natural
mid-sentence pause, and the premature-cutoff rate is the price. Nothing had ever
measured it, which is why the sweep exists.

### What landed

`96233e6` restructure · `dc27faa` CI pinning · `ca86b60` C2 · `5a98e24` C5 ·
`734a7a2` C4 · `1ec7fea` C3 · `81c1f01` BLE gate — the §4.2 list in full, in
dependency order, one commit each, each with the regression test that fails
without it.

Then the measure half:

- The pipeline is instrumented with the eight §4.3 marks. `speech_end` and
  `endpoint_decided` are new and span the term Q2 identifies; every previous
  timer started at the endpoint decision, so the largest single latency term sat
  outside the instrumented window entirely.
- `TurnTimer` writes one JSON row per turn, opt-in via `OLIVIA_LATENCY_LOG`, with
  `peak_vram_mb` and the `silence_end_s` in force so the sweep's three runs can
  share one file.
- `tools/sweep.py` sets the window and reports p50/p95 per stage against a
  manual cutoff tally.
- DoD row 3 has a runner: `tests/personality/test_consistency_gate.py`.
- CI runs on `windows-latest` as well as `ubuntu-latest`, and compares the two
  newest committed bench results instead of uploading an artifact and stopping.

### What did not land, and where it went

- **C1** (`ContinuousSTT` feeds 1600-sample windows to a VAD that takes 512) and
  **C6** (wake-word stream opens float32 where openWakeWord needs int16) →
  Sprint 3 §7.0, as the plan directs. Neither is on a live path.
- **`reset_states()` is still called nowhere in the repository.** Silero is an
  LSTM and its hidden state is never reset between utterances — on the live path,
  not just the dead one — and `voice.py` shares one process-wide instance across
  every session. Belongs with C1.
- **The sweep itself.** The harness is built; the 20 spoken turns at each of
  0.5 / 0.3 / 0.2 with a cutoff tally are hardware- and human-bound.

### The lesson worth carrying

The C5 fix introduced a seventh silent no-op on the day the rule against them
was written — a stage name recorded but never declared, dropped by a guard
commented "typo safety". Details in `REV3_CORRECTIONS.md` §D. The response was a
test that greps `src/` for undeclared stage names, not a warning: the failure
mode of a warning is a log line nobody reads.

### How to run the sweep

```bash
# PowerShell: $env:OLIVIA_LATENCY_LOG = "data/latency_log.jsonl"
export OLIVIA_LATENCY_LOG=data/latency_log.jsonl
python run_olivia.py

python tools/sweep.py --set 0.5     # then hold 20 turns, counting cutoffs
python tools/sweep.py --set 0.3     # 20 more
python tools/sweep.py --set 0.2     # 20 more

python tools/sweep.py --report --cutoffs 0.5=0,0.3=2,0.2=7
```

Writes `benchmarks/baselines/{date}_{sha}_sprint0-baseline.{json,md}`. Commit
both — that table is §4.6's third row and the input to Sprint 3's target.
