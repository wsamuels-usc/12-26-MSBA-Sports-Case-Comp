"""Phase 2 validation: possessions, stints and team ratings for every configured season.

Build first: ``python -m src.pipeline``. Then: ``pytest -q``.
"""
import pytest

from src import config, validate


@pytest.mark.parametrize("season", config.SEASONS)
def test_phase2(season):
    failed = [f"{c.name}: {c.detail}" for c in validate.phase2_checks(season) if not c.passed]
    assert not failed, "\n".join(failed)
