"""Il codice deve rispettare configs/schema.yaml e docs/INTERFACES.md."""

import numpy as np
import pytest
import yaml

from env.config import ROOT
from env.contracts import TrafficForecast, TrafficHistory, persistence_forecaster
from env.network import LANE_LABELS, PHASES, GridTopology
from env.observables import OBSERVATION_SIZE


@pytest.fixture(scope="module")
def schema():
    return yaml.safe_load((ROOT / "configs" / "schema.yaml").read_text(encoding="utf-8"))


def make_history(steps=30, valid=30):
    mask = np.zeros((steps, 4, 8), dtype=bool)
    mask[steps - valid :] = True
    counts = np.where(mask, np.arange(steps)[:, None, None], 0).astype(np.float32)
    return TrafficHistory(np.arange(steps) * 10, counts, mask)


def test_schema_matches_code(schema, config):
    assert tuple(schema["lanes"]) == LANE_LABELS
    assert {k: tuple(v) for k, v in schema["actions"].items()} == PHASES
    assert list(schema["actions"]) == list(PHASES)
    assert tuple(schema["intersections_2x2"]) == GridTopology(2, 2).intersections
    assert schema["observation"]["size"] == OBSERVATION_SIZE
    assert sum(f["size"] for f in schema["observation"]["fields"]) == OBSERVATION_SIZE
    forecast = schema["forecast"]
    assert forecast["interval_sec"] == config.signal.control_interval_sec
    assert forecast["history_steps"] == config.forecast.history_steps
    assert forecast["horizon_steps"] == config.forecast.horizon_steps


def test_persistence_forecast_is_mean_of_recent_steps():
    forecast = persistence_forecaster(6, 10, window=2)(make_history())
    assert forecast.predicted_arrivals.shape == (6, 4, 8)
    np.testing.assert_allclose(forecast.predicted_arrivals, 28.5)


def test_persistence_ignores_padding():
    np.testing.assert_allclose(
        persistence_forecaster(6, 10, window=6)(make_history(valid=1)).predicted_arrivals, 29
    )
    np.testing.assert_allclose(
        persistence_forecaster(6, 10)(make_history(valid=0)).predicted_arrivals, 0
    )


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf])
def test_forecast_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="finiti"):
        TrafficForecast(np.full((6, 4, 8), bad), 6, 10, "x")


def test_history_rejects_wrong_mask():
    with pytest.raises(ValueError, match="valid_mask"):
        TrafficHistory(np.arange(3), np.zeros((3, 4, 8)), np.zeros((3, 4, 8)))
