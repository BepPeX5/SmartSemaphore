"""Domanda di traffico sintetica: esogena (non dipende dal controller) e riproducibile dal seed.

I partenti sono un processo di Poisson non omogeneo: ogni famiglia di scenario definisce un tasso
nel tempo e una direzione prevalente; il seed ne estrae i parametri (ora e altezza del picco, ...).
Due episodi della stessa famiglia si somigliano ma non sono mai uguali.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from env.network import GridTopology

SCENARIOS = ("normal", "rush", "unseen")

# Intervalli di seed disgiunti: un episodio appartiene a un solo split per costruzione.
SPLIT_OFFSETS = {"train": 0, "val": 1_000_000, "test": 2_000_000}
SPLIT_SIZE = 1_000_000

# Peso relativo delle destinazioni: metà circa del traffico attraversa la griglia in linea retta.
STRAIGHT_WEIGHT = 5.0


@dataclass(frozen=True)
class Trip:
    depart: int
    edges: tuple[str, ...]


def episode_seed(split: str, index: int, scenario: str) -> int:
    """Seed dell'episodio `index` di uno split. Lo scenario `unseen` esiste solo nel test."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario sconosciuto: {scenario!r}, attesi {SCENARIOS}")
    if scenario == "unseen" and split != "test":
        raise ValueError("lo scenario 'unseen' è riservato al test: non usarlo per train o val")
    if not 0 <= index < SPLIT_SIZE:
        raise ValueError(f"index deve essere in [0, {SPLIT_SIZE})")
    return SPLIT_OFFSETS[split] + index


def _demand_profile(
    scenario: str, duration: int, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Veicoli/ora per ingresso a ogni secondo, e moltiplicatore per lato d'origine."""
    t = np.arange(duration, dtype=float)
    boost = {side: np.ones(duration) for side in "NESW"}

    def bump(center: float, width: float) -> np.ndarray:
        return np.exp(-0.5 * ((t - center) / width) ** 2)

    if scenario == "normal":
        level = rng.uniform(260, 340)
        period, shift = rng.uniform(1200, 2400), rng.uniform(0, 2 * np.pi)
        return level * (1 + 0.25 * np.sin(2 * np.pi * t / period + shift)), boost
    if scenario == "rush":
        peak = bump(rng.uniform(0.35, 0.65) * duration, rng.uniform(0.12, 0.18) * duration)
        boost["W"] = 1 + rng.uniform(0.5, 1.0) * peak  # pendolari: da ovest verso est
        return rng.uniform(180, 220) + rng.uniform(180, 260) * peak, boost
    if scenario == "unseen":
        # Forma e direzione mai viste in training: due picchi stretti sull'asse nord-sud, opposti.
        first = bump(rng.uniform(0.22, 0.32) * duration, 0.06 * duration)
        second = bump(rng.uniform(0.62, 0.74) * duration, 0.06 * duration)
        boost["N"] = 1 + rng.uniform(0.8, 1.2) * first
        boost["S"] = 1 + rng.uniform(0.8, 1.2) * second
        return rng.uniform(180, 220) + rng.uniform(200, 280) * (first + second), boost
    raise ValueError(f"scenario sconosciuto: {scenario!r}, attesi {SCENARIOS}")


def generate_trips(
    topology: GridTopology, scenario: str, seed: int, duration: int
) -> tuple[Trip, ...]:
    """Genera la lista dei veicoli, ordinata per istante di partenza."""
    # Lo scenario entra nel seed: stesso indice, famiglie diverse -> domande indipendenti.
    rng = np.random.default_rng([seed, SCENARIOS.index(scenario)])
    rate, boost = _demand_profile(scenario, duration, rng)

    trips: list[Trip] = []
    straight = {"N": "S", "S": "N", "E": "W", "W": "E"}
    for origin in topology.boundary_nodes:
        destinations = [d for o, d in topology.routes if o == origin]
        opposite = straight[origin[0]] + origin[1:]
        weights = np.array([STRAIGHT_WEIGHT if d == opposite else 1.0 for d in destinations])
        weights /= weights.sum()
        departures = np.repeat(np.arange(duration), rng.poisson(rate * boost[origin[0]] / 3600.0))
        for depart, k in zip(
            departures, rng.choice(len(destinations), size=len(departures), p=weights), strict=True
        ):
            paths = topology.routes[origin, destinations[k]]
            trips.append(Trip(int(depart), paths[rng.integers(len(paths))]))
    return tuple(sorted(trips, key=lambda trip: (trip.depart, trip.edges)))


def write_routes(trips: tuple[Trip, ...], path: Path) -> None:
    """Scrive il file di rotte SUMO."""
    rows = [
        f'<vehicle id="v{i}" depart="{trip.depart}" departLane="best" departSpeed="max">'
        f'<route edges="{" ".join(trip.edges)}"/></vehicle>'
        for i, trip in enumerate(trips)
    ]
    path.write_text("<routes>\n" + "\n".join(rows) + "\n</routes>\n", encoding="utf-8")
