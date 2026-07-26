"""Regenerate requirements-ci.txt from requirements.txt.

requirements.txt pins the CUDA wheels and is therefore not installable in CI.
Installing only ``.[dev]`` resolves pyproject's ``>=`` floors instead, which
means CI validates a different dependency set than the one developed against.

This script strips the torch pins and the PyTorch extra index from
requirements.txt, leaving the rest as a pip constraints file that CI applies on
top of a CPU torch install. Run it whenever a runtime pin changes; CI verifies
the file is current.

Usage:
    python tools/gen_ci_constraints.py [--check]
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = (ROOT / "requirements.txt", ROOT / "requirements-dev.txt")
TARGET = ROOT / "requirements-ci.txt"

SKIP_PREFIXES = ("torch==", "torchaudio==", "--extra-index-url", "-r ")

HEADER = """\
# CI constraints - the pinned runtime stack, minus the CUDA wheels.
#
# requirements.txt is deliberately not CI-installable: it pins torch==2.10.0+cu128
# from the PyTorch index. But installing `.[dev]` alone resolves pyproject's `>=`
# floors, so CI was validating a *different* dependency set than the one you develop
# against (chromadb 1.5.9 vs the pinned 1.4.1, silero-vad 6.2.1 vs 5.1.2, and so on).
#
# This file is that stack expressed as pip constraints. CI installs CPU torch first,
# then `pip install -c requirements-ci.txt -e ".[dev]"`, so every non-torch package
# resolves to the pinned version while torch stays CPU.
#
# GENERATED FILE - do not edit by hand.
# Regenerate with: python tools/gen_ci_constraints.py
"""


def render() -> str:
    """Build the constraints file body from requirements.txt."""
    lines = [HEADER]
    seen = set()
    for source in SOURCES:
        for raw in source.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if any(line.startswith(prefix) for prefix in SKIP_PREFIXES):
                continue
            # Constraints files may not carry extras: uvicorn[standard]== -> uvicorn==
            line = re.sub(r"^([A-Za-z0-9_.\-]+)\[[^\]]*\]", r"\1", line)
            name = re.split(r"[=<>!~ ]", line, 1)[0].lower()
            if name in seen:
                continue
            seen.add(name)
            lines.append(line)
    return "\n".join(lines) + "\n"


def main() -> int:
    """Write or verify requirements-ci.txt. Returns a process exit code."""
    rendered = render()
    if "--check" in sys.argv:
        current = TARGET.read_text(encoding="utf-8") if TARGET.exists() else ""
        if current != rendered:
            print(
                "requirements-ci.txt is stale. "
                "Run: python tools/gen_ci_constraints.py",
                file=sys.stderr,
            )
            return 1
        print("requirements-ci.txt is up to date")
        return 0
    TARGET.write_text(rendered, encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
