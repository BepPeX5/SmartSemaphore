import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

import env.traffic_env as traffic_env_module
from env.traffic_env import TrafficEnv
from evaluation.baselines import make_controller
from evaluation.rollout import run_episode


def play(env, seed, scenario="rush", policy_seed=0):
    """Episodio con azioni casuali: restituisce osservazioni, reward e storia finale."""
    rng = np.random.default_rng(policy_seed)
    observations, _ = env.reset(seed=seed, options={"scenario": scenario})
    trace, rewards = [np.stack(list(observations.values()))], []
    while env.agents:
        observations, reward, terminated, truncated, _ = env.step(
            {agent: int(rng.integers(4)) for agent in env.agents}
        )
        trace.append(np.stack(list(observations.values())))
        rewards.append(list(reward.values()))
    assert not any(terminated.values()) and all(truncated.values())
    return np.stack(trace), np.array(rewards), env.history()


def test_pettingzoo_api(short_env):
    parallel_api_test(short_env, num_cycles=60)


def test_only_one_simulation_per_process(short_env, config):
    short_env.reset(seed=0)
    with pytest.raises(RuntimeError, match="una sola simulazione"):
        TrafficEnv(config).reset(seed=0)


def test_same_seed_same_episode(short_env):
    first, second, other = play(short_env, 3), play(short_env, 3), play(short_env, 4)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert not np.array_equal(first[0], other[0])


def test_observations_and_rewards_in_range(short_env):
    observations, rewards, _ = play(short_env, 0)
    assert observations.shape == (31, 4, 21) and observations.dtype == np.float32
    assert np.isfinite(observations).all()
    assert observations.min() >= 0 and observations.max() <= 1
    assert rewards.min() >= -1 and rewards.max() <= 0 and rewards.std() > 0


def test_invalid_actions_are_rejected(short_env):
    short_env.reset(seed=0)
    with pytest.raises(ValueError, match="ogni agente"):
        short_env.step({"I00": 0})
    with pytest.raises(ValueError, match="fuori da"):
        short_env.step(dict.fromkeys(short_env.agents, 4))


def test_yellow_precedes_every_phase_change(short_env):
    short_env.reset(seed=0)
    lights, set_lights = [], short_env._set_lights
    short_env._set_lights = lambda agent, state: (
        lights.append((short_env._time, state)) if agent == "I00" else None,
        set_lights(agent, state),
    )
    keep = dict.fromkeys(short_env.agents, 0)
    short_env.step(keep)
    assert lights == []
    short_env.step({**keep, "I00": 2})
    (t_yellow, yellow), (t_green, green) = lights
    assert (t_yellow, t_green) == (10, 13)
    assert "y" in yellow and "G" not in yellow
    assert "G" in green and "y" not in green


def test_metrics_account_for_every_vehicle(config):
    """Su un episodio intero: conservazione dei veicoli e reward coerente con le attese SUMO."""
    env = TrafficEnv(config)
    metrics = run_episode(env, make_controller("fixed_time"), "normal", 5)
    assert metrics["demand_veh"] == len(env.trips)
    assert metrics["completed_veh"] + metrics["unfinished_veh"] == metrics["demand_veh"]
    assert metrics["completed_veh"] > 0.9 * metrics["demand_veh"]
    # Due misure indipendenti della stessa grandezza: code campionate da noi, attese da SUMO.
    from_queues = metrics["mean_queue_veh"] * config.episode.duration_sec
    from_sumo = (metrics["mean_waiting_s"] - metrics["mean_entry_delay_s"]) * len(env.trips)
    assert from_queues == pytest.approx(from_sumo, rel=0.05)


def test_history_has_no_future_information(short_env, monkeypatch):
    """Cambiando la domanda DOPO t, la storia visibile a t deve restare identica."""
    cutoff = 150
    original = traffic_env_module.generate_trips

    def history_at_cutoff():
        short_env.reset(seed=1, options={"scenario": "rush"})
        while short_env.state_snapshot.time < cutoff:
            short_env.step(dict.fromkeys(short_env.agents, 0))
        return short_env.history()

    full = history_at_cutoff()
    monkeypatch.setattr(
        traffic_env_module,
        "generate_trips",
        lambda *args: tuple(t for t in original(*args) if t.depart < cutoff),
    )
    without_future = history_at_cutoff()
    np.testing.assert_array_equal(full.incoming_counts, without_future.incoming_counts)
    assert full.incoming_counts.sum() > 0
    assert full.timestamps[-1] == cutoff
    np.testing.assert_array_equal(full.valid_mask[:, 0, 0], np.arange(30) >= 15)


def test_max_pressure_beats_a_blind_controller(short_env):
    """Controllo di sensatezza: reagire al traffico deve essere meglio che non farlo mai."""
    reactive = run_episode(short_env, make_controller("max_pressure"), "rush", 0)
    stuck = run_episode(short_env, make_controller("fixed_time:1-0-0-0"), "rush", 0)
    assert reactive["mean_delay_s"] < stuck["mean_delay_s"]
