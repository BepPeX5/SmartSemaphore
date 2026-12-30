"""Imprevisti: rendono l'episodio più difficile senza cambiare la domanda di auto.

Lo scenario dice QUANTE auto arrivano, la condizione dice COSA succede sulla strada. Sono scelte
indipendenti: con lo stesso seed le auto sono identiche con e senza imprevisto. Osservazioni, azioni
e reward non cambiano: gli agenti non vengono avvisati, vedono solo l'effetto sulle code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from env.network import MOVEMENTS, SIDES, GridTopology
from env.traffic_generation import SCENARIOS

CONDITIONS = ("none", "lane_closure", "incident", "rain", "pedestrians")
OBSTACLE_PREFIX = "obstacle"

# Pioggia: la FHWA riporta su strade con semafori -10/-25% di velocità e -2/-21% di flusso di
# saturazione. Qui -15% di velocità desiderata e più distanza (tau: 1,2 s invece di 1,0).
RAIN_VEHICLE_TYPE = (
    '<vType id="DEFAULT_VEHTYPE" speedFactor="normc(0.85,0.1,0.2,2)" tau="1.2" accel="2.0" '
    'decel="3.5"/>'
)
PEDESTRIANS_PER_HOUR = 300.0  # per incrocio
WALK_DISTANCE_M = 40.0  # tratto percorso sul marciapiede prima e dopo le strisce


@dataclass(frozen=True)
class Obstacle:
    """Mezzo fermo che chiude una corsia in ingresso a un incrocio fra `start` ed `end`."""

    name: str
    intersection: int  # indice dell'incrocio
    lane: int  # indice in LANE_LABELS
    distance_m: float  # distanza del muso dalla linea di stop
    length_m: float
    start: int
    end: int


def _condition_rng(condition: str, scenario: str, seed: int) -> np.random.Generator:
    """Generatore separato da quello della domanda, che così resta la stessa."""
    return np.random.default_rng([seed, SCENARIOS.index(scenario), CONDITIONS.index(condition)])


def generate_obstacles(
    topology: GridTopology, condition: str, scenario: str, seed: int, duration: int
) -> tuple[Obstacle, ...]:
    """Un blocco ogni quattro incroci (almeno uno), in posizione e momento estratti dal seed.

    - `lane_closure`: un mezzo da lavoro chiude una corsia per 35-50% dell'episodio;
    - `incident`: due auto chiudono TUTTA la strada per 3-5 minuti, poi una libera la sua corsia e
      l'altra resta. In totale dura 10-15 minuti (su un episodio di un'ora).
    """
    if condition not in ("lane_closure", "incident"):
        return ()
    rng = _condition_rng(condition, scenario, seed)
    count = max(1, len(topology.intersections) // 4)
    approaches = rng.choice(len(topology.intersections) * len(SIDES), size=count, replace=False)
    obstacles = []
    for k, approach in enumerate(approaches.tolist()):
        intersection, side = divmod(approach, len(SIDES))
        lanes = side * len(MOVEMENTS) + rng.permutation(len(MOVEMENTS))
        distance = float(rng.uniform(50, 80))
        if condition == "lane_closure":
            length, start = 12.0, rng.uniform(0.15, 0.35)
            spans = [rng.uniform(0.35, 0.50)]
        else:
            length, start = 5.0, rng.uniform(0.25, 0.50)
            spans = [rng.uniform(10 / 60, 15 / 60), rng.uniform(3 / 60, 5 / 60)]
        for j, (lane, span) in enumerate(zip(lanes.tolist(), spans, strict=False)):
            begin, end = int(start * duration), int((start + span) * duration)
            name = f"{OBSTACLE_PREFIX}_{k}_{j}"
            obstacles.append(Obstacle(name, intersection, lane, distance, length, begin, end))
    return tuple(obstacles)


def _pedestrian_rows(topology: GridTopology, scenario: str, seed: int, duration: int) -> list[str]:
    """Ogni pedone attraversa una strada a un incrocio, camminando dritto lungo il marciapiede."""
    rng = _condition_rng("pedestrians", scenario, seed)
    walks = []
    for node in topology.intersections:
        count = rng.poisson(PEDESTRIANS_PER_HOUR * duration / 3600)
        departures = rng.integers(duration, size=count).tolist()
        sides = rng.integers(len(SIDES), size=count).tolist()
        for depart, side in zip(departures, sides, strict=True):
            origin = topology.incoming_edge(node, SIDES[side])
            opposite = topology.exit_sides(SIDES[side], "TR")[0]
            walks.append((depart, origin, f"{node}_{topology.neighbor(node, opposite)}"))
    return [
        f'<person id="p{i}" depart="{depart}" departPos="-{WALK_DISTANCE_M}">'
        f'<walk from="{origin}" to="{target}" arrivalPos="{WALK_DISTANCE_M}"/></person>'
        for i, (depart, origin, target) in enumerate(sorted(walks))
    ]


def write_condition(
    path: Path,
    topology: GridTopology,
    condition: str,
    scenario: str,
    seed: int,
    duration: int,
    obstacles: tuple[Obstacle, ...],
) -> None:
    """Scrive il file SUMO aggiuntivo con ciò che la condizione introduce nella simulazione."""
    rows = []
    if condition == "rain":
        rows.append(RAIN_VEHICLE_TYPE)
    if condition == "pedestrians":
        rows += _pedestrian_rows(topology, scenario, seed, duration)
    for obstacle in sorted(obstacles, key=lambda o: o.start):
        node = topology.intersections[obstacle.intersection]
        side, index = divmod(obstacle.lane, len(MOVEMENTS))
        edge = topology.incoming_edge(node, SIDES[side])
        # Una sosta dichiarata, non un veicolo lentissimo: solo così SUMO fa cambiare corsia a chi
        # segue. La sosta non scade: è l'ambiente a togliere il mezzo all'istante `end`.
        rows.append(
            f'<vType id="{obstacle.name}" length="{obstacle.length_m}"/>'
            f'<vehicle id="{obstacle.name}" type="{obstacle.name}" depart="{obstacle.start}" '
            f'departLane="{index}" departPos="stop" departSpeed="0"><route edges="{edge}"/>'
            f'<stop lane="{edge}_{index}" startPos="-{obstacle.distance_m + 1:.1f}" '
            f'endPos="-{obstacle.distance_m:.1f}" duration="{duration}"/></vehicle>'
        )
    path.write_text("<additional>\n" + "\n".join(rows) + "\n</additional>\n", "utf-8")
