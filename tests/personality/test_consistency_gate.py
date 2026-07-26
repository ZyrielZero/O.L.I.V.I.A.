"""
Definition of Done row 3, as a test that can actually fail.

Row 3 says personality consistency >= 95%, verified by a "40-prompt consistency
script, scored automatically". The script exists — tools/evaluate_personality.py,
50 prompts across seven categories with a forbidden-phrase list — but nothing
invoked it: no CI job, no pytest collection, no script entry point. An
acceptance criterion with no runner at any address is not an acceptance
criterion, so this module is the address.

It cannot run in CI: it needs Ollama and the merged 8B on a GPU. It is marked
`slow` and `gpu` so the ubuntu runner deselects it, exactly as it does for the
rest of the hardware-bound suite. On the dev machine it is one command:

    pytest tests/personality/test_consistency_gate.py -m gpu

The sibling test_character.py checks the rules against fixed sample strings and
never contacts a model. That is a useful unit-level guard and it is not this —
only a live sweep can tell you whether the weights actually carry the voice.
"""

import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

# DoD row 3's threshold. Not a tunable: lowering it to make the suite pass is
# the same move as deleting the row, which §3 of the master reference forbids.
CONSISTENCY_TARGET = 95.0

DEFAULT_MODEL = "olivia-finetuned"


@pytest.fixture(scope="module")
def evaluation():
    """Run the full prompt sweep against the live model, once."""
    ollama = pytest.importorskip("ollama", reason="ollama client not installed")
    from evaluate_personality import PersonalityEvaluator

    try:
        available = {m.get("model", "") for m in ollama.list().get("models", [])}
    except Exception as e:  # noqa: BLE001 - any client failure means "no model"
        pytest.skip(f"Ollama unreachable: {type(e).__name__}: {e}")

    model = next(
        (m for m in available if m.startswith(DEFAULT_MODEL)),
        None,
    )
    if model is None:
        pytest.skip(f"{DEFAULT_MODEL} not pulled; have: {sorted(available)}")

    return PersonalityEvaluator(model).evaluate()


@pytest.mark.personality
@pytest.mark.slow
@pytest.mark.gpu
def test_consistency_meets_dod_row_3(evaluation):
    """Consistency across the full prompt sweep is at or above the DoD target."""
    assert evaluation.consistency >= CONSISTENCY_TARGET, (
        f"consistency {evaluation.consistency:.1f}% < {CONSISTENCY_TARGET}% "
        f"({evaluation.total_failed}/{evaluation.total_prompts} prompts failed)"
    )


@pytest.mark.personality
@pytest.mark.slow
@pytest.mark.gpu
def test_no_forbidden_phrases(evaluation):
    """Row 3's other half: zero forbidden phrases, not merely few."""
    offenders = [
        (r.prompt, issue)
        for r in evaluation.detailed_results
        for issue in r.issues
        if issue.startswith("Forbidden phrase")
    ]

    assert not offenders, f"{len(offenders)} forbidden-phrase hits: {offenders[:5]}"


@pytest.mark.personality
@pytest.mark.slow
@pytest.mark.gpu
def test_every_category_is_exercised(evaluation):
    """A sweep that silently scored nothing would otherwise pass both gates."""
    assert evaluation.total_prompts >= 40, (
        f"only {evaluation.total_prompts} prompts scored; row 3 specifies 40"
    )
    assert evaluation.categories, "no categories scored"
