# Private Assets

This repo ships the O.L.I.V.I.A. engine; the persona, voice, and training data are
**private, gitignored, per-machine assets**. A fresh clone will not run until you
create them. This page is the reconstitution contract.

| Path | What it is | How to create it |
|------|-----------|------------------|
| `config/character.yaml` | Persona configuration (identity, speaking style, TTS params) | Copy `config/character.template.yaml` and customize |
| `assets/voice/reference.wav` | Voice-clone reference clip for TTS (never publish — it lets anyone clone that voice) | Record ~5-15s of clean speech; set its transcript as `tts.reference_text` in `character.yaml` |
| `models/ollama/Modelfile.*` | Ollama model definitions embedding the persona system prompt | Copy `config/Modelfile.template`, then `ollama create <name> -f <file>` |
| `models/checkpoints/` | Fine-tuned model weights | Train with `tools/model_engineering/`, or use a stock Ollama base model |
| `data/training/*.jsonl` | Personal fine-tuning conversation data | Generate with `tools/generate_training_data.py` / your own data |
| `.env` | Environment config (tokens, device settings) | Copy `.env.example` and fill in values |
| `data/memory_db/` | ChromaDB long-term memory | Created automatically on first run |

## Provenance

This repository's history was re-initialized on 2026-07-02 (master plan Phase -1) so that
no private asset ever appears in a public commit. The prior history (through commit
`e090062`) is archived separately and is not reachable from any ref here.

`origin` is the public repository and is the correct and only push target. An earlier
version of this page warned against pushing to it — that warning was written before the
public flip, when the same URL named the private pre-flip repo, and it is no longer
accurate. What it was protecting is still true and is what the table above enforces: the
persona, the voice reference, the checkpoints and the training data are gitignored and
must never enter a commit.

Two things beyond that table stay out of git for the same reason: `.env`, and the Master
Reference plan document, which carries personal context alongside the engineering plan.
`docs/SPRINT_LOG.md` and `docs/REV3_CORRECTIONS.md` are its public surface.
