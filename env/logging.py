"""Registrazione di un episodio: è il formato dei dataset per il predittore.

Ogni episodio produce due file con lo stesso nome:
- `<episode_id>.npz`  array con asse temporale [T, ...], uno per intervallo di controllo;
- `<episode_id>.json` manifest: scenario, seed, split, controller, versioni, metriche finali.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import sumolib

from env.config import ROOT, EnvConfig
from env.network import LANE_LABELS, PHASE_NAMES
from env.observables import NetworkState

LOGGED_FIELDS = ("phase", "vehicles", "queue", "mean_queue", "waiting_time", "arrivals")


def run_metadata(config: EnvConfig) -> dict[str, Any]:
    """Informazioni che servono per riprodurre un run."""

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "config_fingerprint": config.fingerprint(),
        "sumo_version": sumolib.__version__ if hasattr(sumolib, "__version__") else None,
        "python_version": platform.python_version(),
        "platform": platform.system(),
    }


class EpisodeLogger:
    """Accumula gli stati di un episodio e li salva alla fine."""

    def __init__(self) -> None:
        self._time: list[int] = []
        self._rows: dict[str, list[np.ndarray]] = {name: [] for name in LOGGED_FIELDS}
        self._rewards: list[list[float]] = []

    def record(self, state: NetworkState, rewards: dict[str, float]) -> None:
        """Da chiamare dopo ogni `env.step`: `phase` è l'azione appena applicata."""
        self._time.append(state.time)
        for name in LOGGED_FIELDS:
            self._rows[name].append(getattr(state, name))
        self._rewards.append(list(rewards.values()))

    def save(self, directory: Path, episode_id: str, manifest: dict[str, Any]) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{episode_id}.npz"
        np.savez_compressed(
            path,
            timestamps=np.array(self._time),
            rewards=np.array(self._rewards, dtype=np.float32),
            **{
                name: np.stack(rows).astype(np.int8 if name == "phase" else np.float32)
                for name, rows in self._rows.items()
            },
        )
        document = {
            "episode_id": episode_id,
            "lanes": LANE_LABELS,
            "phases": PHASE_NAMES,
            **manifest,
        }
        path.with_suffix(".json").write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return path
