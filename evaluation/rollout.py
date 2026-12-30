"""Esegue un episodio con un controller qualsiasi, neurale o no."""

from __future__ import annotations

from env.logging import EpisodeLogger
from env.traffic_env import TrafficEnv
from evaluation.baselines import Controller


def run_episode(
    env: TrafficEnv,
    controller: Controller,
    scenario: str,
    seed: int,
    logger: EpisodeLogger | None = None,
    condition: str = "none",
) -> dict[str, float]:
    """Restituisce le metriche finali più il ritorno medio per agente e la coda media."""
    env.reset(seed=seed, options={"scenario": scenario, "condition": condition})
    controller.reset(env.config.signal.control_interval_sec)
    total_reward, total_queue, steps = 0.0, 0.0, 0
    while env.agents:
        phases = controller.act(env.state_snapshot)
        _, rewards, *_ = env.step(dict(zip(env.agents, phases.tolist(), strict=True)))
        total_reward += sum(rewards.values()) / len(rewards)
        total_queue += float(env.state_snapshot.mean_queue.sum())
        steps += 1
        if logger is not None:
            logger.record(env.state_snapshot, rewards)
    return {
        **env.episode_metrics,
        "mean_queue_veh": total_queue / steps,
        "return_per_agent": total_reward,
    }
