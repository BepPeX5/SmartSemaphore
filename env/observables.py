"""Stato misurato della rete e sua traduzione nell'osservazione di ogni agente."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from env.network import LANE_LABELS, PHASE_NAMES

PHASE_TIME_SCALE = 60.0
OBSERVATION_SIZE = len(PHASE_NAMES) + 1 + 2 * len(LANE_LABELS)


@dataclass(frozen=True)
class NetworkState:
    """Fotografia della rete all'istante decisionale. Assi: [incroci, 8 corsie] o [incroci]."""

    time: int
    phase: np.ndarray  # [I] indice della fase verde attiva
    phase_elapsed: np.ndarray  # [I] secondi dall'ultimo cambio di fase
    vehicles: np.ndarray  # [I, 8] veicoli presenti ora
    queue: np.ndarray  # [I, 8] veicoli fermi ora (velocità < 0,1 m/s)
    mean_queue: np.ndarray  # [I, 8] veicoli fermi, media sull'ultimo intervallo di controllo
    waiting_time: np.ndarray  # [I, 8] secondi di attesa dei veicoli ora in corsia
    arrivals: np.ndarray  # [I, 8] veicoli passati sulla spira nell'ultimo intervallo
    downstream: np.ndarray  # [I, 8] veicoli per corsia sugli edge a valle della manovra
    capacity: np.ndarray  # [I, 8] veicoli che la corsia può contenere


def build_observation(state: NetworkState, index: int) -> np.ndarray:
    """Osservazione locale dell'incrocio `index`: vedi `observation` in configs/schema.yaml."""
    phase = np.zeros(len(PHASE_NAMES))
    phase[state.phase[index]] = 1.0
    elapsed = min(state.phase_elapsed[index] / PHASE_TIME_SCALE, 1.0)
    density = np.minimum(state.vehicles[index] / state.capacity[index], 1.0)
    queue = np.minimum(state.queue[index] / state.capacity[index], 1.0)
    return np.concatenate([phase, [elapsed], density, queue]).astype(np.float32)
