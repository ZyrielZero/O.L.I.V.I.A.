#!/usr/bin/env python
"""Silence sweep and baseline report for the voice pipeline (Sprint 0 §4.3).

The pipeline's largest latency term is the VAD silence window, and until the
turn log existed nothing measured it: every stage timer started at the endpoint
decision, which is the moment that window *expires*. `silence_end_s` is runtime
tunable down to a 0.2 s floor, so roughly 300 ms is recoverable with a settings
call and no code at all — but at 0.2 s you get cut off on every natural
mid-sentence pause. The premature-cutoff rate is the price of that recovery, and
nothing in the repository counts it.

So the sweep measures both sides. Three runs of the same 20 turns at 0.5, 0.3
and 0.2, each producing latency *and* a cutoff count. The resulting table is
what tells you Sprint 3's real ceiling: the gap between what a dumb timeout can
buy and what semantic endpointing has to buy on top.

Usage:
    # 1. point the server at a turn log and start it
    export OLIVIA_LATENCY_LOG=data/latency_log.jsonl   # PowerShell: $env:...

    # 2. before each run, set the silence window
    python tools/sweep.py --set 0.5

    # 3. hold 20 normal spoken turns, counting the ones she cut you off on

    # 4. repeat for 0.3 and 0.2, then report
    python tools/sweep.py --report --cutoffs 0.5=0,0.3=2,0.2=7 --tag sprint0
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional
from urllib import error, request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from olivia.observability.metrics import TURN_MARKS  # noqa: E402

DEFAULT_LOG = PROJECT_ROOT / "data" / "latency_log.jsonl"
# Deliberately not benchmarks/results/, which holds tools/bench.py output and is
# what bench_compare.py reads pairwise. Sweep rows have a different schema and a
# different job (a point-in-time baseline, not a before/after), and mixing them
# would make the regression comparison silently compare unlike things.
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "baselines"
DEFAULT_API = "http://127.0.0.1:8000"

# Consecutive marks define the per-stage intervals. The first row is the one
# Sprint 0 exists to produce and Sprint 3 exists to shrink.
INTERVALS = [
    ("endpoint", "speech_end", "endpoint_decided"),
    ("stt", "endpoint_decided", "stt_done"),
    ("context", "stt_done", "context_done"),
    ("llm_ttft", "context_done", "llm_first_token"),
    ("sentence_1", "llm_first_token", "first_sentence"),
    ("tts_ttfb", "first_sentence", "tts_first_audio"),
    ("playback", "tts_first_audio", "playback_start"),
    ("voice_to_voice", "speech_end", "tts_first_audio"),
]

# One vocabulary, checked rather than assumed: a mark renamed in metrics.py and
# not here would otherwise show up as a table of empty cells, which reads like
# "the pipeline was fast" instead of "the report is broken".
_unknown = {m for _, a, b in INTERVALS for m in (a, b)} - set(TURN_MARKS)
if _unknown:
    raise RuntimeError(f"sweep INTERVALS reference undeclared turn marks: {_unknown}")


def _percentile(samples: List[float], pct: float) -> float:
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct) - 1))
    return ordered[idx]


def _summarize(samples: List[float]) -> Optional[Dict[str, float]]:
    if not samples:
        return None
    return {
        "p50_ms": round(statistics.median(samples), 1),
        "p95_ms": round(_percentile(samples, 0.95), 1),
        "n": len(samples),
    }


def set_silence(value: float, api: str) -> None:
    """Point the running server at a new silence window and echo what stuck."""
    body = json.dumps({"silence_end_s": value}).encode()
    req = request.Request(
        f"{api}/api/settings",
        data=body,
        method="PUT",
        headers={"Content-Type": "application/json"},
    )
    try:
        with request.urlopen(req, timeout=10) as resp:
            settings = json.load(resp)
    except error.URLError as e:
        sys.exit(f"Could not reach the API at {api}: {e}\nIs the server running?")

    actual = settings.get("silence_end_s")
    print(f"silence_end_s = {actual}")
    if actual != value:
        # The field is pydantic-validated with a 0.2 floor, so a rejected value
        # comes back as the old one rather than as an error.
        print(f"  WARNING: asked for {value}, server kept {actual} (floor is 0.2)")


def load_rows(path: Path) -> List[dict]:
    """Read the turn log, skipping rows with no usable base mark."""
    if not path.exists():
        sys.exit(
            f"No turn log at {path}.\n"
            f"Set OLIVIA_LATENCY_LOG={path} before starting the server, then "
            f"hold some spoken turns."
        )
    rows, skipped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("base") != "speech_end":
            # A max-utterance cutoff has no last-voiced-frame origin, so its
            # numbers are not comparable. Dropped loudly, not quietly.
            skipped += 1
            continue
        rows.append(row)
    if skipped:
        print(f"note: skipped {skipped} turn(s) with no speech_end mark")
    return rows


def report(
    rows: List[dict],
    cutoffs: Dict[float, int],
    tag: str,
    log_path: Path,
) -> dict:
    """Group turns by silence_end_s and summarize every stage interval."""
    by_setting: Dict[float, List[dict]] = defaultdict(list)
    for row in rows:
        by_setting[row.get("silence_end_s", 0.0)].append(row)

    settings_out = {}
    for setting in sorted(by_setting, reverse=True):
        turns = by_setting[setting]
        stages = {}
        for name, start, end in INTERVALS:
            samples = [
                row[end] - row[start]
                for row in turns
                if start in row and end in row
            ]
            if (summary := _summarize(samples)) is not None:
                stages[name] = summary

        vram = [row["peak_vram_mb"] for row in turns if row.get("peak_vram_mb")]
        cut = cutoffs.get(setting)
        settings_out[f"{setting}"] = {
            "turns": len(turns),
            "stages": stages,
            "peak_vram_mb": round(max(vram), 1) if vram else None,
            "premature_cutoffs": cut,
            "cutoff_rate": round(cut / len(turns), 3) if cut is not None and turns else None,
        }

    missing = [s for s in by_setting if s not in cutoffs]
    if missing:
        print(
            f"note: no cutoff count given for {sorted(missing)} - "
            f"the latency half of the trade is meaningless without it"
        )

    return {
        "tag": tag,
        "date": date.today().isoformat(),
        "git_sha": _git_sha(),
        "source_log": str(log_path),
        "total_turns": len(rows),
        "settings": settings_out,
    }


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, cwd=PROJECT_ROOT,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def render_markdown(result: dict) -> str:
    """The table that goes in the repository, per §4.6."""
    # Deliberately ASCII: this string is both written to a file and printed to
    # a Windows console, which is cp1252 by default and mangles em-dashes.
    lines = [
        f"# Sprint 0 baseline - {result['date']} ({result['git_sha']})",
        "",
        f"{result['total_turns']} turns. All figures are milliseconds, "
        f"measured from the last voiced frame.",
        "",
    ]
    names = [n for n, _, _ in INTERVALS]
    header = "| silence_end_s | " + " | ".join(names) + " | cutoff rate | peak VRAM |"
    lines += [header, "|" + "---|" * (len(names) + 3)]

    for setting, data in result["settings"].items():
        cells = []
        for name in names:
            stage = data["stages"].get(name)
            cells.append(f"{stage['p50_ms']} / {stage['p95_ms']}" if stage else "n/a")
        rate = data["cutoff_rate"]
        vram = data["peak_vram_mb"]
        lines.append(
            f"| {setting} (n={data['turns']}) | "
            + " | ".join(cells)
            + f" | {'n/a' if rate is None else f'{rate:.0%}'}"
            + f" | {'n/a' if vram is None else f'{vram} MB'} |"
        )

    lines += ["", "Cells are p50 / p95.", ""]
    return "\n".join(lines)


def main() -> None:
    """Set the silence window, or report on the turns already logged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", type=float, metavar="SECONDS",
                        help="PUT silence_end_s on the running server and exit")
    parser.add_argument("--report", action="store_true",
                        help="summarize the turn log")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--cutoffs", default="",
                        help="manual tally, e.g. 0.5=0,0.3=2,0.2=7")
    parser.add_argument("--tag", default="sprint0-baseline")
    parser.add_argument("--out", type=Path,
                        help="override the results JSON path")
    args = parser.parse_args()

    if args.set is not None:
        set_silence(args.set, args.api)
        return

    if not args.report:
        parser.error("pass --set SECONDS or --report")

    cutoffs = {}
    for pair in filter(None, (p.strip() for p in args.cutoffs.split(","))):
        setting, _, count = pair.partition("=")
        cutoffs[float(setting)] = int(count)

    rows = load_rows(args.log)
    if not rows:
        sys.exit("Turn log has no usable rows yet.")

    result = report(rows, cutoffs, args.tag, args.log)

    out = args.out or RESULTS_DIR / f"{result['date']}_{result['git_sha']}_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    md = render_markdown(result)
    md_path = out.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")

    print(md)
    print(f"wrote {out}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
