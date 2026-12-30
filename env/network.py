"""Rete stradale: topologia della griglia, ordine canonico delle corsie, fasi semaforiche.

Convenzioni (valgono in tutto il progetto, vedi docs/INTERFACES.md):
- incrocio `I<riga><colonna>`; nodi di bordo `N0, N1, E0, ...` da cui il traffico entra ed esce;
- edge `<da>_<a>`, per esempio `N0_I00`;
- ogni ingresso ha due corsie: indice SUMO 0 = dritto + destra (TR), indice 1 = solo sinistra (L).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import sumolib

from env.config import ROOT, NetworkConfig

SIDES = ("N", "E", "S", "W")
MOVEMENTS = ("TR", "L")
LANE_LABELS = tuple(f"{side}_{movement}" for side in SIDES for movement in MOVEMENTS)

# Fase verde -> corsie servite. Le quattro fasi non hanno conflitti interni: la svolta a
# sinistra è sempre protetta. L'ordine definisce l'indice dell'azione.
PHASES: dict[str, tuple[str, str]] = {
    "NS_TR": ("N_TR", "S_TR"),
    "NS_L": ("N_L", "S_L"),
    "EW_TR": ("E_TR", "W_TR"),
    "EW_L": ("E_L", "W_L"),
}
PHASE_NAMES = tuple(PHASES)

_OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
_LEFT_EXIT = {"N": "E", "E": "S", "S": "W", "W": "N"}  # chi arriva da N va a sud: sinistra = est
_RIGHT_EXIT = {"N": "W", "W": "S", "S": "E", "E": "N"}


@dataclass(frozen=True)
class GridTopology:
    """Struttura logica della griglia, indipendente da SUMO."""

    rows: int
    cols: int

    @cached_property
    def intersections(self) -> tuple[str, ...]:
        return tuple(f"I{r}{c}" for r in range(self.rows) for c in range(self.cols))

    @cached_property
    def boundary_nodes(self) -> tuple[str, ...]:
        vertical = [f"{side}{c}" for side in ("N", "S") for c in range(self.cols)]
        horizontal = [f"{side}{r}" for side in ("E", "W") for r in range(self.rows)]
        return tuple(vertical + horizontal)

    def neighbor(self, intersection: str, side: str) -> str:
        """Nodo adiacente a `intersection` sul lato indicato (incrocio o bordo)."""
        r, c = int(intersection[1]), int(intersection[2])
        dr, dc = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}[side]
        nr, nc = r + dr, c + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols:
            return f"I{nr}{nc}"
        return f"{side}{c if side in 'NS' else r}"

    def incoming_edge(self, intersection: str, side: str) -> str:
        return f"{self.neighbor(intersection, side)}_{intersection}"

    def incoming_lanes(self, intersection: str, pedestrians: bool = False) -> tuple[str, ...]:
        """Id SUMO delle 8 corsie in ingresso, nell'ordine di LANE_LABELS.

        Sulla rete con i pedoni l'indice 0 è il marciapiede e le corsie scalano di uno.
        """
        return tuple(
            f"{self.incoming_edge(intersection, side)}_{index + pedestrians}"
            for side in SIDES
            for index in range(len(MOVEMENTS))
        )

    def exit_sides(self, side: str, movement: str) -> tuple[str, ...]:
        if movement == "L":
            return (_LEFT_EXIT[side],)
        return (_OPPOSITE[side], _RIGHT_EXIT[side])

    def downstream_edges(self, intersection: str, side: str, movement: str) -> tuple[str, ...]:
        return tuple(
            f"{intersection}_{self.neighbor(intersection, out)}"
            for out in self.exit_sides(side, movement)
        )

    @cached_property
    def routes(self) -> dict[tuple[str, str], tuple[tuple[str, ...], ...]]:
        """Tutti i percorsi più brevi per ogni coppia (origine, destinazione) di bordo."""
        found: dict[tuple[str, str], list[tuple[str, ...]]] = {}
        for origin in self.boundary_nodes:
            start = next(
                n for n in self.intersections for s in SIDES if self.neighbor(n, s) == origin
            )
            frontier = [(origin, start)]
            reached: dict[str, int] = {}
            while frontier:
                following = []
                for path in frontier:
                    for side in SIDES:
                        node = self.neighbor(path[-1], side)
                        if node in path:
                            continue
                        if node in self.intersections:
                            following.append((*path, node))
                        elif reached.setdefault(node, len(path)) == len(path):
                            edges = tuple(
                                f"{a}_{b}" for a, b in zip((*path,), (*path[1:], node), strict=True)
                            )
                            found.setdefault((origin, node), []).append(edges)
                frontier = following
        return {od: tuple(sorted(paths)) for od, paths in sorted(found.items())}


def green_state(controlled_lanes: list[str], lane_order: tuple[str, ...], phase: int) -> str:
    """Stringa di stato SUMO: `G` per i collegamenti delle corsie servite, `r` per gli altri."""
    served = PHASES[PHASE_NAMES[phase]]
    label_of = dict(zip(lane_order, LANE_LABELS, strict=True))
    return "".join("G" if label_of[lane] in served else "r" for lane in controlled_lanes)


def crossing_state(phase: int, walk: bool) -> str:
    """Stato delle quattro strisce pedonali di un incrocio, nell'ordine di SIDES.

    Si attraversa un lato mentre passano le auto parallele: i lati est e ovest con `NS_TR`, i lati
    nord e sud con `EW_TR`. Le auto che svoltano a destra trovano i pedoni e danno la precedenza.
    """
    open_sides = {"NS_TR": "EW", "EW_TR": "NS"}.get(PHASE_NAMES[phase], "")
    return "".join("G" if walk and side in open_sides else "r" for side in SIDES)


def yellow_state(current: str, following: str) -> str:
    """Giallo solo per i collegamenti che stanno per perdere il verde."""
    return "".join(
        "y" if a == "G" and b != "G" else a for a, b in zip(current, following, strict=True)
    )


def build_network(
    config: NetworkConfig, cache_dir: Path | None = None, pedestrians: bool = False
) -> Path:
    """Genera (una volta sola) il file `.net.xml` con netconvert e ne restituisce il percorso.

    Con `pedestrians=True` aggiunge marciapiedi e strisce: è un file di rete diverso.
    """
    cache_dir = cache_dir or ROOT / ".cache" / "networks"
    params = "_".join(f"{v:g}" for v in asdict(config).values())
    target = cache_dir / f"grid_{params}{'_ped' * pedestrians}.net.xml"
    if target.exists():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)

    topology = GridTopology(config.rows, config.cols)
    block = config.block_length_m

    def position(node: str) -> tuple[float, float]:
        if node.startswith("I"):
            return int(node[2]) * block, -int(node[1]) * block
        k = int(node[1]) * block
        return {
            "N": (k, block),
            "S": (k, -config.rows * block),
            "W": (-block, -k),
            "E": (config.cols * block, -k),
        }[node[0]]

    nodes, edges, connections = [], set(), []
    for node in topology.intersections + topology.boundary_nodes:
        x, y = position(node)
        kind = "traffic_light" if node.startswith("I") else "priority"
        nodes.append(f'<node id="{node}" x="{x}" y="{y}" type="{kind}"/>')
    for node in topology.intersections:
        for side in SIDES:
            other = topology.neighbor(node, side)
            edges |= {(node, other), (other, node)}
            for index, movement in enumerate(MOVEMENTS):
                for out in topology.downstream_edges(node, side, movement):
                    connections.append(
                        f'<connection from="{topology.incoming_edge(node, side)}" to="{out}" '
                        f'fromLane="{index + pedestrians}" toLane="{index + pedestrians}"/>'
                    )
            if pedestrians:
                connections.append(
                    f'<crossing node="{node}" edges="{other}_{node} {node}_{other}" width="3"/>'
                )
    sidewalk = 'sidewalkWidth="2" ' if pedestrians else ""
    edge_xml = [
        f'<edge id="{a}_{b}" from="{a}" to="{b}" numLanes="2" {sidewalk}'
        f'speed="{config.speed_limit_mps}"/>'
        for a, b in sorted(edges)
    ]

    with tempfile.TemporaryDirectory(prefix="smartsem_net_") as tmp:
        for name, tag, rows in (
            ("grid.nod.xml", "nodes", nodes),
            ("grid.edg.xml", "edges", edge_xml),
            ("grid.con.xml", "connections", connections),
        ):
            Path(tmp, name).write_text(f"<{tag}>\n" + "\n".join(rows) + f"\n</{tag}>\n", "utf-8")
        subprocess.run(
            [
                sumolib.checkBinary("netconvert"),
                "--node-files=grid.nod.xml",
                "--edge-files=grid.edg.xml",
                "--connection-files=grid.con.xml",
                "--no-turnarounds=true",
                "--output-file=grid.net.xml",
            ],
            cwd=tmp,
            check=True,
            capture_output=True,
            text=True,
        )
        # Scrittura atomica: più processi possono generare la stessa rete senza corromperla.
        partial = target.with_suffix(f".{os.getpid()}.tmp")
        partial.write_bytes(Path(tmp, "grid.net.xml").read_bytes())
        partial.replace(target)
    return target
