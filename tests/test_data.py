"""Контракт V01 и порядок банковских контактов."""



import pytest

from mlproject import validate
from mlproject.data import leakage_report

pytestmark = pytest.mark.data


def test_columns_match_schema(sample_df, schema):
    assert validate.check_columns(sample_df, schema) == []


def test_types_match_schema(sample_df, schema):
    assert validate.check_types(sample_df, schema) == []


def test_no_unexpected_missing(sample_df, schema):
    assert validate.check_nulls(sample_df, schema) == []


def test_ids_are_unique(sample_df, schema):
    assert validate.check_unique(sample_df, schema) == []


def test_values_in_allowed_ranges(sample_df, schema):
    assert validate.check_ranges(sample_df, schema) == []


def test_splits_do_not_leak(splits, cfg):
    report = leakage_report(splits, cfg)
    assert report["ok"], report

def test_no_future_information(sample_df, cfg):
    features = set(cfg["features"]["numeric"] + cfg["features"]["categorical"])
    assert features == set(sample_df.columns) - {"y", "row_id"}
    assert "duration" not in sample_df and len(features) == 10


def test_history_consistency(sample_df):
    no_history = sample_df.previous == 0
    assert (no_history == (sample_df.pdays == -1)).all()
    assert sample_df.loc[no_history, "poutcome"].eq("unknown").all()


def test_temporal_order(splits):
    train, val, test = (splits[key].row_id for key in ("train", "val", "test"))
    assert train.max() < val.min() < val.max() < test.min()
    assert all(ids.is_monotonic_increasing for ids in (train, val, test))
