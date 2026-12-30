"""Ambiente multi-agente (PettingZoo Parallel API): un agente per semaforo.

env = TrafficEnv()
observations, infos = env.reset(seed=0, options={"scenario": "rush"})
while env.agents:
    actions = {agent: 0 for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
env.episode_metrics
"""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter, deque
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import sumolib
from gymnasium import spaces
from pettingzoo import ParallelEnv

from env.conditions import (
    CONDITIONS,
    OBSTACLE_PREFIX,
    Obstacle,
    generate_obstacles,
    write_condition,
)
from env.config import EnvConfig, load_config
from env.contracts import TrafficHistory
from env.network import (
    LANE_LABELS,
    PHASE_NAMES,
    SIDES,
    GridTopology,
    build_network,
    crossing_state,
    green_state,
    yellow_state,
)
from env.observables import OBSERVATION_SIZE, NetworkState, build_observation
from env.reward import queue_reward
from env.traffic_generation import SCENARIOS, generate_trips, write_routes
from env.trip_metrics import episode_metrics

VEHICLE_SPACE_M = 7.5  # lunghezza (5 m) + distanza minima (2,5 m) del veicolo standard SUMO
# Dal secondo 6 di ogni intervallo nessun pedone inizia più ad attraversare: chi è già sulle strisce
# ha 4 s più i 3 s di giallo per finire. A chi è ancora lì le auto danno la precedenza.
WALK_END_SEC = 6


class TrafficEnv(ParallelEnv):
    """Griglia di semafori simulata con SUMO.

    Con `gui=False` usa libsumo, che gira dentro il processo Python: molto veloce, ma ammette UNA
    sola simulazione per processo. Per episodi in parallelo usare più processi.
    """

    metadata: ClassVar[dict[str, Any]] = {"name": "smart_semaphore_v0", "render_modes": []}
    _libsumo_owner: ClassVar[TrafficEnv | None] = None
    step_length: ClassVar[float] = 1.0  # secondi per passo SUMO
    gui_options: tuple[str, ...] = ("--delay", "100")

    def __init__(
        self,
        config: EnvConfig | None = None,
        scenario: str = "normal",
        gui: bool = False,
        condition: str = "none",
    ) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario sconosciuto: {scenario!r}, attesi {SCENARIOS}")
        self.config = config or load_config()
        self.scenario = scenario
        self.condition = condition
        self.gui = gui
        self.render_mode = None
        self.topology = GridTopology(self.config.network.rows, self.config.network.cols)
        self.possible_agents = list(self.topology.intersections)
        self.agents: list[str] = []
        self.observation_spaces = {
            agent: spaces.Box(0.0, 1.0, (OBSERVATION_SIZE,), np.float32)
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: spaces.Discrete(len(PHASE_NAMES)) for agent in self.possible_agents
        }
        self.episode_metrics: dict[str, float] | None = None
        self.seed: int | None = None

        self._downstream = [
            [self.topology.downstream_edges(agent, *label.split("_")) for label in LANE_LABELS]
            for agent in self.possible_agents
        ]
        self._seed_source = np.random.default_rng()
        self._sumo: Any = None
        self._workdir: Path | None = None

    # ------------------------------------------------------------------ API PettingZoo

    def observation_space(self, agent: str) -> spaces.Box:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Discrete:
        return self.action_spaces[agent]

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        """Nuovo episodio. `seed` determina la domanda, gli imprevisti e la casualità di SUMO.

        `options` può contenere `scenario` (quante auto) e `condition` (quale imprevisto).
        """
        self.close()
        self.seed = int(self._seed_source.integers(2**31)) if seed is None else int(seed)
        self.scenario = (options or {}).get("scenario", self.scenario)
        self.condition = (options or {}).get("condition", self.condition)
        if self.condition not in CONDITIONS:
            raise ValueError(f"condizione sconosciuta: {self.condition!r}, attese {CONDITIONS}")
        duration = self.config.episode.duration_sec
        self.trips = generate_trips(self.topology, self.scenario, self.seed, duration)
        self.obstacles = generate_obstacles(
            self.topology, self.condition, self.scenario, self.seed, duration
        )
        self._pedestrians = self.condition == "pedestrians"
        self._lanes = [
            self.topology.incoming_lanes(agent, self._pedestrians) for agent in self.possible_agents
        ]
        self._start_simulation()

        n = len(self.possible_agents)
        self.agents = list(self.possible_agents)
        self.episode_metrics = None
        self._time = 0
        self._phase = np.zeros(n, dtype=np.int64)
        self._last_switch = np.zeros(n, dtype=np.int64)
        self._seen_by_detector: list[set[str]] = [set() for _ in range(n * len(SIDES))]
        self._history: deque[np.ndarray] = deque(maxlen=self.config.forecast.history_steps)

        self._controlled_lanes = []
        for index, agent in enumerate(self.possible_agents):
            links = self._sumo.trafficlight.getControlledLinks(agent)
            # Gli ultimi quattro collegamenti, se ci sono i pedoni, sono le strisce.
            cars = links[: -len(SIDES)] if self._pedestrians else links
            self._controlled_lanes.append([link[0][0] for link in cars])
            self._set_lights(agent, self._green(index, 0))
        capacity = [
            [self._sumo.lane.getLength(lane) / VEHICLE_SPACE_M for lane in lanes]
            for lanes in self._lanes
        ]
        self._capacity = np.array(capacity)

        zeros = np.zeros((n, len(LANE_LABELS)))
        self.state_snapshot = self._measure(mean_queue=zeros, arrivals=zeros)
        return self._observations(), {agent: {} for agent in self.agents}

    def step(self, actions: dict[str, int]) -> tuple[dict, dict, dict, dict, dict]:
        """Applica una fase per semaforo e avanza di `control_interval_sec` secondi."""
        if not self.agents:
            raise RuntimeError("episodio finito o non iniziato: chiamare reset()")
        if set(actions) != set(self.agents):
            raise ValueError(f"serve un'azione per ogni agente {self.agents}, ricevute {actions}")
        targets = np.array([int(actions[agent]) for agent in self.agents])
        if np.any((targets < 0) | (targets >= len(PHASE_NAMES))):
            raise ValueError(f"azione fuori da [0, {len(PHASE_NAMES)}): {actions}")

        switching = np.flatnonzero(targets != self._phase)
        for i in switching:
            before = self._green(i, self._phase[i], walk=False)
            after = self._green(i, targets[i], walk=False)
            self._set_lights(self.agents[i], yellow_state(before, after))
        if self._pedestrians:
            for i in np.flatnonzero(targets == self._phase):
                self._set_lights(self.agents[i], self._green(i, targets[i]))
        self._last_switch[switching] = self._time
        self._phase = targets

        interval = self.config.signal.control_interval_sec
        queue_sum = np.zeros_like(self._capacity)
        arrivals = np.zeros_like(self._capacity)
        for second in range(interval):
            if second == self.config.signal.yellow_sec:
                for i in switching:
                    self._set_lights(self.agents[i], self._green(i, targets[i]))
            if self._pedestrians and second == WALK_END_SEC:
                for i, agent in enumerate(self.agents):
                    self._set_lights(agent, self._green(i, targets[i], walk=False))
            self._advance_one_second()
            self._time += 1
            queue_sum += self._without_obstacles(self._sumo.lane.getLastStepHaltingNumber)
            arrivals += self._count_arrivals()
            self._clear_obstacles()

        self._history.append(arrivals)
        self.state_snapshot = self._measure(queue_sum / interval, arrivals)
        observations = self._observations()
        rewards = dict(zip(self.agents, queue_reward(self.state_snapshot).tolist(), strict=True))
        # Il traffico non ha stati terminali: l'episodio finisce solo per limite di tempo, quindi
        # `truncated` e mai `terminated` (nel DQN il bootstrap resta attivo sull'ultimo passo).
        truncated = self._time >= self.config.episode.duration_sec
        terminations = dict.fromkeys(self.agents, False)
        truncations = dict.fromkeys(self.agents, truncated)
        infos: dict[str, dict] = {agent: {} for agent in self.agents}
        if truncated:
            self._finish_episode()
            infos = {agent: {"episode_metrics": self.episode_metrics} for agent in self.agents}
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def close(self) -> None:
        if self._sumo is not None:
            self._sumo.close()
            self._sumo = None
            if TrafficEnv._libsumo_owner is self:
                TrafficEnv._libsumo_owner = None
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None
        self.agents = []

    # ------------------------------------------------------------------ per il predittore

    def history(self) -> TrafficHistory:
        """Arrivi degli ultimi `history_steps` intervalli conclusi, con padding iniziale."""
        steps = self.config.forecast.history_steps
        interval = self.config.signal.control_interval_sec
        known = len(self._history)
        counts = np.zeros((steps, *self._capacity.shape), dtype=np.float32)
        mask = np.zeros(counts.shape, dtype=bool)
        if known:
            counts[-known:] = np.stack(self._history)
            mask[-known:] = True
        timestamps = self._time - interval * np.arange(steps - 1, -1, -1)
        return TrafficHistory(timestamps, counts, mask)

    # ------------------------------------------------------------------ dettagli SUMO

    def _start_simulation(self) -> None:
        self._workdir = Path(tempfile.mkdtemp(prefix="smartsem_"))
        write_routes(self.trips, self._workdir / "demand.rou.xml")
        additional = [self._workdir / "detectors.add.xml"]
        if self.condition != "none":
            additional.append(self._workdir / "condition.add.xml")
            write_condition(
                additional[-1],
                self.topology,
                self.condition,
                self.scenario,
                self.seed,
                self.config.episode.duration_sec,
                self.obstacles,
            )
        self._write_detectors(self._workdir / "detectors.add.xml")
        command = [
            sumolib.checkBinary("sumo-gui" if self.gui else "sumo"),
            "--net-file", str(build_network(self.config.network, pedestrians=self._pedestrians)),
            "--route-files", str(self._workdir / "demand.rou.xml"),
            "--additional-files", ",".join(map(str, additional)),
            "--tripinfo-output", str(self._workdir / "tripinfo.xml"),
            "--tripinfo-output.write-unfinished", "true",
            "--tripinfo-output.write-undeparted", "true",
            "--seed", str(self.seed % 2**31),
            "--step-length", str(self.step_length),
            "--time-to-teleport", "-1",  # nessun veicolo "sparisce" per sbloccare un ingorgo
            "--no-step-log", "true",
            "--no-warnings", "true",
        ]  # fmt: skip
        if self.gui:
            import traci

            traci.start([*command, "--start", "--quit-on-end", *self.gui_options])
            self._sumo = traci
            return
        import libsumo

        if TrafficEnv._libsumo_owner is not None:
            raise RuntimeError(
                "libsumo ammette una sola simulazione per processo: chiudere l'altro TrafficEnv "
                "con close() oppure usare processi separati"
            )
        libsumo.start(command)
        TrafficEnv._libsumo_owner = self
        self._sumo = libsumo

    def _write_detectors(self, path: Path) -> None:
        distance = self.config.network.detector_distance_m
        rows = [
            f'<inductionLoop id="det_{lane}" lane="{lane}" pos="-{distance}" period="3600" '
            f'file="NUL"/>'
            for lanes in self._lanes
            for lane in lanes
        ]
        path.write_text("<additional>\n" + "\n".join(rows) + "\n</additional>\n", "utf-8")

    def _advance_one_second(self) -> None:
        self._sumo.simulationStep()

    def _green(self, index: int, phase: int, walk: bool = True) -> str:
        cars = green_state(self._controlled_lanes[index], self._lanes[index], int(phase))
        return cars + crossing_state(int(phase), walk) if self._pedestrians else cars

    def _set_lights(self, agent: str, state: str) -> None:
        self._sumo.trafficlight.setRedYellowGreenState(agent, state)

    def _read_lanes(self, getter) -> np.ndarray:
        return np.array([[getter(lane) for lane in lanes] for lanes in self._lanes], dtype=float)

    def _without_obstacles(self, getter) -> np.ndarray:
        """Veicoli per corsia, senza contare i mezzi che la bloccano: non sono traffico."""
        counts = self._read_lanes(getter)
        for obstacle in self._active_obstacles():
            counts[obstacle.intersection, obstacle.lane] -= 1
        return counts

    def _active_obstacles(self) -> list[Obstacle]:
        """Ostacoli ora sulla strada: SUMO li inserisce appena trova lo spazio per farlo."""
        return [
            obstacle
            for obstacle in self.obstacles
            if obstacle.start <= self._time <= obstacle.end
            and obstacle.name
            in self._sumo.lane.getLastStepVehicleIDs(
                self._lanes[obstacle.intersection][obstacle.lane]
            )
        ]

    def _clear_obstacles(self) -> None:
        for obstacle in self.obstacles:
            if obstacle.end == self._time and obstacle in self._active_obstacles():
                self._sumo.vehicle.remove(obstacle.name)

    def _count_arrivals(self) -> np.ndarray:
        """Veicoli nuovi sulle spire nell'ultimo secondo.

        Ogni veicolo conta una volta per approccio, anche se si ferma sulla spira o cambia corsia.
        """
        counts = np.zeros_like(self._capacity)
        for i, lanes in enumerate(self._lanes):
            for j, lane in enumerate(lanes):
                seen = self._seen_by_detector[i * len(SIDES) + j // 2]
                for vehicle in self._sumo.inductionloop.getLastStepVehicleIDs(f"det_{lane}"):
                    if vehicle not in seen and not vehicle.startswith(OBSTACLE_PREFIX):
                        seen.add(vehicle)
                        counts[i, j] += 1
        return counts

    def _measure(self, mean_queue: np.ndarray, arrivals: np.ndarray) -> NetworkState:
        blocked = Counter(
            self.topology.incoming_edge(
                self.possible_agents[obstacle.intersection], SIDES[obstacle.lane // 2]
            )
            for obstacle in self._active_obstacles()
        )

        def edge_count(edge: str) -> int:
            return self._sumo.edge.getLastStepVehicleNumber(edge) - blocked[edge]

        downstream = [
            [np.mean([edge_count(edge) / 2 for edge in edges]) for edges in per_lane]
            for per_lane in self._downstream
        ]
        waiting_time = self._read_lanes(self._sumo.lane.getWaitingTime)
        for obstacle in self._active_obstacles():
            waiting_time[obstacle.intersection, obstacle.lane] -= self._sumo.vehicle.getWaitingTime(
                obstacle.name
            )
        return NetworkState(
            time=self._time,
            phase=self._phase.copy(),
            phase_elapsed=self._time - self._last_switch,
            vehicles=self._without_obstacles(self._sumo.lane.getLastStepVehicleNumber),
            queue=self._without_obstacles(self._sumo.lane.getLastStepHaltingNumber),
            mean_queue=mean_queue,
            waiting_time=waiting_time,
            arrivals=arrivals,
            downstream=np.array(downstream),
            capacity=self._capacity,
        )

    def _observations(self) -> dict[str, np.ndarray]:
        return {
            agent: build_observation(self.state_snapshot, i)
            for i, agent in enumerate(self.possible_agents)
        }

    def _finish_episode(self) -> None:
        workdir = self._workdir
        self._sumo.close()  # SUMO completa il file tripinfo solo alla chiusura
        self._sumo = None
        if TrafficEnv._libsumo_owner is self:
            TrafficEnv._libsumo_owner = None
        self.episode_metrics = episode_metrics(
            workdir / "tripinfo.xml", len(self.trips), self.config.episode.duration_sec
        )
        shutil.rmtree(workdir, ignore_errors=True)
        self._workdir = None
