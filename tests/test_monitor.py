"""Свойства симуляции CRM и интерпретация мер сдвига."""

import pandas as pd
import pytest

from mlproject.monitor import _drift_columns, simulate_shift

pytestmark = pytest.mark.data


def test_simulation_preserves_contacts_and_labels(cfg, sample_df):
    before = sample_df.copy(deep=True)
    altered = simulate_shift(sample_df, cfg["monitoring"]["shift"], cfg["project"]["seed"])
    pd.testing.assert_frame_equal(sample_df, before)
    unaffected = ["row_id", "y", "day", "month", "balance", "campaign", "housing", "loan"]
    pd.testing.assert_frame_equal(altered[unaffected], before[unaffected])
    assert altered.contact.eq("unknown").all()
    assert altered.poutcome.eq("unknown").all()
    assert altered.pdays.eq(-1).all() and altered.previous.eq(0).all()


@pytest.mark.parametrize(("method", "value", "expected"), [
    ("K-S p_value", 0.02, True),
    ("chi-square p_value", 0.87, False),
    ("Jensen-Shannon distance", 0.8, True),
    ("Wasserstein distance (normed)", 0.01, False),
])
def test_distance_vs_significance(method, value, expected):
    config = {"type": "ValueDrift", "column": "example", "method": method, "threshold": 0.05}
    columns, _ = _drift_columns({"metrics": [{"config": config, "value": value}]})
    assert columns[0]["drifted"] is expected
