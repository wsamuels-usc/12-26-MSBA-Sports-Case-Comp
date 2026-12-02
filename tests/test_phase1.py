"""Phase 1 validation (CLAUDE.md "Validation checks"), run against the processed files for every configured season.

Build first: ``python -m src.pipeline``. Then: ``pytest -q``.
"""
import pytest

from src import config, validate


@pytest.mark.parametrize("season", config.SEASONS)
def test_phase1(season):
    failed = [f"{c.name}: {c.detail}" for c in validate.phase1_checks(season) if not c.passed]
    assert not failed, "\n".join(failed)
