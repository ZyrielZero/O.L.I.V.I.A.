# Corrections for Master Reference rev3

Recorded in the shape §2.2 uses — claim, what execution showed, impact — rather
than quietly patched, so you know which statements in rev2 to distrust if you
reread it. Produced 26 July 2026 while closing out Sprint 0.

## A. The hardware

Every performance claim in rev2 is written against an RTX 4080 SUPER with 16 GB.
The machine is not that. Read off the device:

```
torch 2.10.0+cu128
NVIDIA GeForce RTX 5060 Laptop GPU
total_memory  7.96 GB
capability    (12, 0)     # Blackwell, sm_120
```

`requirements.txt:22` already pins `torch==2.10.0+cu128`, which is the Blackwell
requirement and is inconsistent with the 4080 narrative — the repository knew,
the document didn't. **Half the assumed VRAM**, and that changes several
conclusions rather than merely annotating them.

| rev2 claim | What is true | Impact |
|---|---|---|
| §5.1 "Your 4080 SUPER will not be the bottleneck" (Parakeet) | Still true, but on the model's size, not the card's. Parakeet is 600 M params with a 2 GB floor and runs through onnx-asr on onnxruntime, not torch | Conclusion unchanged; reasoning re-grounded. Sprint 1 is still the lowest-risk change in the plan |
| §17 service table: Ollama ~6 GB + ChatterBox ~2 GB | That is 8.0 GB against 7.96 GB available. Not headroom — over the line, before the vision track exists | Sprint 2's Branch A (Pocket TTS on CPU) stops being a nice-to-have and becomes the structural fix. DoD row 4's 500 MB creep allowance has nowhere to come from |
| §8.1 "4-bit, r=16 … fits the 4080 easily" | A 16 GB claim. QLoRA on an 8B at r=16 with 4-bit base is roughly 6–10 GB depending on sequence length and batch size — plausible on 8 GB only with short sequences, batch 1 and gradient checkpointing | Verify before Sprint 4 week, not during it. If it doesn't fit, the fallback is renting an hour of cloud GPU for the training run only — the merge and the GGUF export are unaffected |
| §15 Screen awareness "competes for VRAM — Sprint 2 Branch A is what makes room" | Correct, and now load-bearing rather than advisory | At 8 GB, Branch A may be the only way the post-1.0 vision track fits at all |
| §6.2 Branch B "the GPU alternates: synthesise n, generate n+1" | Alternation was framed as a latency strategy. On 8 GB it is also a residency strategy | Strengthens Branch B's design, weakens its VRAM position against Branch A |
| Appendix A verified figures | No GPU row | Add one. It is the single most-referenced number in Part I and it was never verified |

**What does not change:** the architecture, the sprint order, the six DoD rows,
and the cascade argument in §10 — none of which depend on card size. The bugs
were all local and the fixes are all landed.

**New measurement, added this sprint.** The turn log now carries
`peak_vram_mb` per turn (`observability/metrics.py:peak_vram_mb`), so the
Sprint 0 baseline answers the VRAM question with data instead of arithmetic.
DoD row 4 is the row this feeds.

## B. The personality scorer is a different file

§3.3 and §8.1 both say the 619-line scorer behind DoD row 3 is
`tools/eval/quality.py` and that it is invoked by nothing.

Half right, wrong file:

- `tools/eval/quality.py` is 585 lines and is a **general quality-tester
  library** — STT WER, LLM coherence, TTS synthesis, memory recall. Classes with
  async methods, no CLI, no `main()`. It is not a personality scorer and never
  was.
- `tools/evaluate_personality.py` is 564 lines and **is** DoD row 3's scorer: 50
  prompts across seven categories, a 23-entry `FORBIDDEN_PHRASES` list, an emoji
  and asterisk-action check, per-category rules, a `--compare` mode against a
  second model, and a working `main()` with argparse.

So the criterion was better off than rev2 thought — the script exists and runs
today with `python tools/evaluate_personality.py --model olivia-finetuned`. What
was genuinely missing is a *runner at a known address*: no CI job, no pytest
collection, no script entry.

Fixed this sprint by `tests/personality/test_consistency_gate.py`, marked `slow`
and `gpu` so CI deselects it exactly as it does the rest of the hardware-bound
suite. Three assertions: consistency ≥ 95 %, zero forbidden phrases, and that
the sweep scored ≥ 40 prompts — the last because a sweep that silently scored
nothing would otherwise pass the first two.

Note the count: 50 prompts, not 40. DoD row 3 says "40-prompt consistency
script". The row is unchanged and still met; the script simply exceeds it.

## C. The settings verb

§3.1 and §4.3 both say "a `PATCH /api/settings`". The route is
`PUT /api/settings` (`api/routes/settings.py:37`) with PATCH semantics — it
takes a partial body via `SettingsUpdate` and merges. `tools/sweep.py --set`
uses the correct verb.

## D. A seventh silent no-op, created by the sixth fix

Appendix B carries the risk row "a seventh silent no-op exists that this pass did
not find." One did, and the pass itself created it.

`5a98e24` — the C5 fix — added `get_metrics().record("memory_ms", ...)` to the
voice path. `memory_ms` was not in `observability/metrics.py:STAGES`, and
`record()` dropped unknown stages silently under a comment reading "typo
safety". Every memory-retrieval timing sample on the voice path was discarded,
while `/health` reported a pipeline that simply had no memory step in it.

The C5 fix itself is correct — context genuinely reaches `chat_stream`. Only its
instrumentation was dead. This is the §3.2 pattern exactly: a wrong assumption
about a contract, absorbed by a handler broad enough to hide it. It is worth
recording that the pattern reproduced itself inside the commit that was fixing
an instance of it, on the same day, in a codebase that had just written the rule
down.

The response is the rule, not the patch: `record()` now warns, and
`tests/unit/test_metrics.py` greps `src/` for every recorded stage name and
fails the build if one is undeclared. A test beats a warning here, because the
failure mode of the warning is a log line nobody reads.

## E. Sprint 0's own status

For §4.6's log. Items 4.1 and 4.2 landed in full — restructure plus all six
repair items, in the prescribed dependency order, one commit each, each with a
regression test. Suite went 381 → 408 passing.

C1 and C6 remain open and are recorded against Sprint 3 §7.0 as the plan
directs. `reset_states()` is still called nowhere, and the Silero model is still
a process-wide singleton shared across sessions (`core/speech/stt.py:26-50`,
`api/routes/voice.py:87-90`) — both belong with C1.

The §4.3 harness now exists and the endpoint term is measurable for the first
time. What remains is the part only you can do: 20 spoken turns at each of three
`silence_end_s` settings, with the cutoff tally.

## F. The machine, again (2 Aug 2026)

§A corrected rev2's 4080 SUPER to an RTX 5060 Laptop — read off the device,
accurately. But its supporting inference overreached: the `torch==2.10.0+cu128`
pin was presented as evidence the repository "knew" about Blackwell, and a cu128
pin is equally normal on Ada. What §A actually established is which machine
Sprint 0 ran on, not which machine the project runs on.

There are two machines. Sprint 0, and §A itself, ran on the 5060 laptop
(7.96 GB). On 2 Aug 2026 development moved to the desktop rev2 originally
described — RTX 4080 SUPER, 16376 MiB, sm_89, driver 591.86, read off this
device by `nvidia-smi`, which arrived with no project environment installed at
all. **The desktop is now the primary machine for both development and
runtime.**

| §A claim | What is true now | Impact |
|---|---|---|
| The dev machine is an RTX 5060 Laptop, 7.96 GB | That was Sprint 0's machine. Primary is the 4080 SUPER desktop, 16 GB, as of 2 Aug 2026 | Every 8 GB-premised conclusion below relaxes; laptop feasibility becomes a secondary question, not the budget |
| Ollama ~6 GB + ChatterBox ~2 GB is "over the line" | 8.0 GB against 16 GB is comfortable headroom | Sprint 2 Branch A (Pocket TTS on CPU) reverts from structural fix to latency/efficiency option. DoD row 4's creep allowance exists again |
| §8.1 QLoRA fit "verify before Sprint 4 week" | Being measured empirically on this box; 4-bit r=16 on 16 GB is the regime rev2 assumed | Verification still lands (numbers beat assumptions), but the cloud-GPU fallback is unlikely to be needed |
| Branch A "may be the only way the vision track fits" | On 16 GB the vision track has room even beside resident Ollama + ChatterBox | Advisory again, not load-bearing |

What carries over unchanged: every measurement Sprint 0 committed is a laptop
number — the harness-validation bench JSON, `peak_vram_mb` samples, and the
§4.3 latency marks. Label desktop results as desktop results and never let
`bench_compare.py` diff across the machine boundary as if it were a code
change. The still-pending silence sweep now runs on the desktop, since the
desktop is where the application will live; its report should say so. The
laptop remains a secondary target, so where 8 GB feasibility notes exist (the
capped QLoRA run), keep them.
