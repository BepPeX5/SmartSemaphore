"""Gli imprevisti devono cambiare la strada e nient'altro: né la domanda, né il contratto."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from env.conditions import CONDITIONS, OBSTACLE_PREFIX, generate_obstacles
from env.config import load_config
from env.network import PHASE_NAMES, SIDES, GridTopology, build_network, crossing_state
from env.traffic_env import TrafficEnv
from evaluation.baselines import make_controller
from evaluation.rollout import run_episode

GRID = GridTopology(2, 2)


def play(env, condition, seed=0):
    observations, _ = env.reset(seed=seed, options={"scenario": "rush", "condition": condition})
    trace, trips = [np.stack(list(observations.values()))], env.trips
    while env.agents:
        action = env.state_snapshot.time // 30 % 4
        observations, *_ = env.step(dict.fromkeys(env.agents, action))
        trace.append(np.stack(list(observations.values())))
    return np.stack(trace), trips, env.episode_metrics


@pytest.mark.parametrize("condition", [c for c in CONDITIONS if c != "none"])
def test_condition_changes_traffic_but_not_demand_or_contract(short_env, condition):
    plain, trips, _ = play(short_env, "none")
    altered, same_trips, metrics = play(short_env, condition)
    repeated, *_ = play(short_env, condition)
    assert trips == same_trips
    assert metrics["demand_veh"] == len(trips)
    assert altered.shape == plain.shape
    assert altered.min() >= 0 and altered.max() <= 1
    assert not np.array_equal(plain, altered)
    np.testing.assert_array_equal(altered, repeated)


def test_unknown_condition_is_rejected(short_env):
    with pytest.raises(ValueError, match="condizione sconosciuta"):
        short_env.reset(seed=0, options={"condition": "neve"})


@pytest.mark.parametrize("condition", ["lane_closure", "incident"])
def test_obstacles_are_reproducible_and_scale_with_the_network(condition):
    first = generate_obstacles(GRID, condition, "rush", 1, 3600)
    assert first == generate_obstacles(GRID, condition, "rush", 1, 3600)
    assert first != generate_obstacles(GRID, condition, "rush", 2, 3600)
    assert all(0 < o.start < o.end < 3600 for o in first)
    per_block = {"lane_closure": 1, "incident": 2}[condition]
    assert len(first) == per_block
    large = generate_obstacles(GridTopology(4, 4), condition, "rush", 1, 3600)
    assert len(large) == 4 * per_block


@pytest.mark.parametrize("condition", ["lane_closure", "incident"])
def test_obstacle_stays_put_is_bypassed_and_is_not_counted(config, condition):
    """Sta fermo nella sua corsia per tutto il tempo previsto, e poi la strada torna libera."""
    env = TrafficEnv(config)
    env.reset(seed=1, options={"scenario": "normal", "condition": condition})
    controller = make_controller("fixed_time")
    controller.reset(10)
    obstacle = env.obstacles[0]  # quello che resta più a lungo
    lane = env._lanes[obstacle.intersection][obstacle.lane]
    present = []
    while env.agents:
        phases = controller.act(env.state_snapshot).tolist()
        env.step(dict(zip(env.agents, phases, strict=True)))
        if env.agents and obstacle.name in env._sumo.vehicle.getIDList():
            present.append(env._time)
            on_lane = env._sumo.lane.getLastStepVehicleIDs(lane)
            assert obstacle.name in on_lane
            counted = env.state_snapshot.vehicles[obstacle.intersection, obstacle.lane]
            assert counted == sum(not v.startswith(OBSTACLE_PREFIX) for v in on_lane)
    assert present[0] - obstacle.start < 60
    assert obstacle.end - 10 <= present[-1] <= obstacle.end
    assert env.episode_metrics["undeparted_veh"] == 0
    assert env.episode_metrics["completed_veh"] > 0.9 * env.episode_metrics["demand_veh"]


def test_crossings_open_only_with_parallel_traffic():
    config = load_config().network
    root = ET.parse(build_network(config, pedestrians=True)).getroot()
    for node in GRID.intersections:
        for k, side in enumerate(SIDES):
            crossing = root.find(f"edge[@id=':{node}_c{k}']")
            assert GRID.incoming_edge(node, side) in crossing.get("crossingEdges").split()
            link = root.find(f"connection[@to=':{node}_c{k}']")
            assert int(link.get("linkIndex")) == 12 + k
    states = {name: crossing_state(i, walk=True) for i, name in enumerate(PHASE_NAMES)}
    assert states == {"NS_TR": "rGrG", "NS_L": "rrrr", "EW_TR": "GrGr", "EW_L": "rrrr"}
    assert crossing_state(0, walk=False) == "rrrr"


def test_pedestrians_cross_and_their_delay_is_reported(config):
    env = TrafficEnv(config)
    metrics = run_episode(env, make_controller("max_pressure"), "normal", 0, None, "pedestrians")
    assert 0 < metrics["mean_pedestrian_delay_s"] < 200
    assert metrics["completed_veh"] > 0.9 * metrics["demand_veh"]
