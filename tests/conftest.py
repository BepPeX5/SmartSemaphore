from dataclasses import replace

import pytest

from env.config import EpisodeConfig, load_config
from env.traffic_env import TrafficEnv


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture
def short_env(config):
    """Ambiente 2x2 con episodi di 5 minuti."""
    env = TrafficEnv(replace(config, episode=EpisodeConfig(duration_sec=300)))
    yield env
    env.close()
