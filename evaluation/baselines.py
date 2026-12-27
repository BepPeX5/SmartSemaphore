"""Controller non neurali: il metro con cui si misura il RL.

Un controller riceve lo stato della rete e sceglie una fase per incrocio. Usa la stessa
interfaccia di azione degli agenti RL, quindi rispetta gli stessi vincoli (giallo, intervallo).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from env.network import LANE_LABELS, PHASE_NAMES, PHASES
from env.observables import NetworkState


class Controller(Protocol):
    name: str

    def reset(self, control_interval_sec: int) -> None:
        """Chiamato all'inizio di ogni episodio."""

    def act(self, state: NetworkState) -> np.ndarray:
        """Indice di fase per ogni incrocio, shape [incroci]."""


class FixedTime:
    """Ciclo fisso, uguale per tutti gli incroci e indipendente dal traffico."""

    name = "fixed_time"

    def __init__(self, steps_per_phase: tuple[int, ...] = (3, 1, 3, 1)) -> None:
        if len(steps_per_phase) != len(PHASE_NAMES):
            raise ValueError("serve una durata per ogni fase")
        self._cycle = np.repeat(np.arange(len(PHASE_NAMES)), steps_per_phase)
        self._step_sec: int | None = None

    def reset(self, control_interval_sec: int) -> None:
        self._step_sec = control_interval_sec

    def act(self, state: NetworkState) -> np.ndarray:
        step = state.time // self._step_sec
        return np.full(len(state.phase), self._cycle[step % len(self._cycle)])


class MaxPressure:
    """Dà il verde alla fase con più pressione: veicoli in ingresso meno veicoli a valle.

    Reattivo e senza parametri da addestrare; è una baseline forte in letteratura (Varaiya, 2013).
    A parità di pressione mantiene la fase corrente, per non sprecare tempo in giallo.
    """

    name = "max_pressure"
    _served = np.array(
        [[label in PHASES[phase] for label in LANE_LABELS] for phase in PHASE_NAMES], dtype=float
    )

    def reset(self, control_interval_sec: int) -> None:
        pass

    def act(self, state: NetworkState) -> np.ndarray:
        pressure = (state.vehicles - state.downstream) @ self._served.T  # [incroci, fasi]
        rows = np.arange(len(state.phase))
        keep = pressure[rows, state.phase] >= pressure.max(axis=1)
        return np.where(keep, state.phase, pressure.argmax(axis=1))


def make_controller(spec: str) -> Controller:
    """Crea un controller dal nome; `fixed_time:4-2-4-2` specifica la durata delle fasi in step."""
    name, _, plan = spec.partition(":")
    if name == FixedTime.name:
        return FixedTime(tuple(int(n) for n in plan.split("-"))) if plan else FixedTime()
    if name == MaxPressure.name and not plan:
        return MaxPressure()
    raise ValueError(f"controller sconosciuto: {spec!r}")
