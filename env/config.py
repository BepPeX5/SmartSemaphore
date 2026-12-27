"""Configurazione tipizzata dell'ambiente, letta dai file YAML in `configs/`."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "env_2x2.yaml"


@dataclass(frozen=True)
class NetworkConfig:
    rows: int
    cols: int
    block_length_m: float
    speed_limit_mps: float
    detector_distance_m: float


@dataclass(frozen=True)
class SignalConfig:
    control_interval_sec: int
    yellow_sec: int


@dataclass(frozen=True)
class EpisodeConfig:
    duration_sec: int


@dataclass(frozen=True)
class ForecastConfig:
    history_steps: int
    horizon_steps: int


@dataclass(frozen=True)
class EnvConfig:
    network: NetworkConfig
    signal: SignalConfig
    episode: EpisodeConfig
    forecast: ForecastConfig

    def __post_init__(self) -> None:
        if not 0 < self.signal.yellow_sec < self.signal.control_interval_sec:
            raise ValueError("yellow_sec deve essere compreso fra 0 e control_interval_sec")
        if self.episode.duration_sec % self.signal.control_interval_sec:
            raise ValueError("duration_sec deve essere multiplo di control_interval_sec")
        if not 0 < self.network.detector_distance_m < self.network.block_length_m - 30:
            raise ValueError("la spira deve stare dentro la corsia, lontano dall'incrocio a monte")

    @property
    def steps_per_episode(self) -> int:
        return self.episode.duration_sec // self.signal.control_interval_sec

    def fingerprint(self) -> str:
        """Hash breve della configurazione: finisce nei manifest per riconoscere i run."""
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:12]


def load_config(path: str | Path = DEFAULT_CONFIG) -> EnvConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return EnvConfig(
        network=NetworkConfig(**raw["network"]),
        signal=SignalConfig(**raw["signal"]),
        episode=EpisodeConfig(**raw["episode"]),
        forecast=ForecastConfig(**raw["forecast"]),
    )
