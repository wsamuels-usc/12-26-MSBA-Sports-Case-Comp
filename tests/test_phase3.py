"""Phase 3 validation: WP model, leverage and game-situation tags for every configured season.

Build first: ``python -m src.pipeline``. Then: ``pytest -q``.
"""
import pytest

from src import config, validate


@pytest.mark.parametrize("season", config.SEASONS)
def test_phase3(season):
    failed = [f"{c.name}: {c.detail}" for c in validate.phase3_checks(season) if not c.passed]
    assert not failed, "\n".join(failed)
