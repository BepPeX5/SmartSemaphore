import pytest

from env.network import GridTopology
from env.traffic_generation import SCENARIOS, episode_seed, generate_trips

GRID = GridTopology(2, 2)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_demand_is_reproducible_and_seed_dependent(scenario):
    trips = generate_trips(GRID, scenario, 1, 3600)
    assert trips == generate_trips(GRID, scenario, 1, 3600)
    assert trips != generate_trips(GRID, scenario, 2, 3600)
    assert 1500 < len(trips) < 4000
    assert all(0 <= trip.depart < 3600 for trip in trips)


def test_splits_are_disjoint_and_unseen_is_test_only():
    seeds = [{episode_seed(s, i, "rush") for i in range(500)} for s in ("train", "val", "test")]
    assert len(set.union(*seeds)) == 1500
    with pytest.raises(ValueError, match="riservato al test"):
        episode_seed("train", 0, "unseen")
