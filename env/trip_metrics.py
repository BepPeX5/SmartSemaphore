"""Metriche di fine episodio, calcolate da SUMO veicolo per veicolo (file tripinfo)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from env.conditions import OBSTACLE_PREFIX


def episode_metrics(tripinfo: Path, demand: int, duration: int) -> dict[str, float]:
    """Riassume l'episodio su TUTTI i veicoli generati.

    Contano anche i veicoli ancora in rete o mai entrati per mancanza di spazio: altrimenti un
    controller che lascia le code irrisolte a fine episodio sembrerebbe migliore di quanto è.
    I mezzi che bloccano la strada non sono traffico e restano fuori. Il ritardo dei pedoni è una
    voce a parte, presente solo negli episodi con i pedoni.
    """
    root = ET.parse(tripinfo).getroot()
    delay, waiting, entry_delay, completed, undeparted = [], [], [], 0, 0
    for trip in root.iter("tripinfo"):
        if trip.get("id").startswith(OBSTACLE_PREFIX):
            continue
        in_network = float(trip.get("depart", -1)) >= 0
        lost = float(trip.get("timeLoss", 0)) if in_network else 0.0
        stopped = float(trip.get("waitingTime", 0)) if in_network else 0.0
        outside = max(float(trip.get("departDelay", 0)), 0.0)
        delay.append(lost + outside)
        waiting.append(stopped + outside)
        entry_delay.append(outside)
        completed += float(trip.get("arrival", -1)) >= 0
        undeparted += not in_network
    if len(delay) != demand:
        raise RuntimeError(f"tripinfo contiene {len(delay)} veicoli, attesi {demand}")

    def mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    walks = [max(float(walk.get("timeLoss")), 0.0) for walk in root.iter("walk")]
    pedestrians = {"mean_pedestrian_delay_s": mean(walks)} if walks else {}
    return {
        "demand_veh": demand,
        "completed_veh": completed,
        "unfinished_veh": demand - completed,
        "undeparted_veh": undeparted,
        "throughput_veh_h": completed * 3600.0 / duration,
        "mean_delay_s": mean(delay),
        "p95_delay_s": float(np.percentile(delay, 95)) if delay else 0.0,
        "mean_waiting_s": mean(waiting),
        "mean_entry_delay_s": mean(entry_delay),
        **pedestrians,
    }
