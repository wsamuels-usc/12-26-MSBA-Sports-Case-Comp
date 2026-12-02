"""Phase 4 validation: RAPM, LBV, splits, stability and the filter table for every configured season.

Build first: ``python -m src.pipeline``. Then: ``pytest -q``.
"""
import pytest

from src import config, validate


@pytest.mark.parametrize("season", config.SEASONS)
def test_phase4(season):
    failed = [f"{c.name}: {c.detail}" for c in validate.phase4_checks(season) if not c.passed]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("season", config.SEASONS)
def test_filter_table(season):
    failed = [f"{c.name}: {c.detail}" for c in validate.filter_table_checks(season) if not c.passed]
    assert not failed, "\n".join(failed)
