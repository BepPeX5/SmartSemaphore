"""Reward di training. Le metriche finali sono altrove, in env/trip_metrics.py."""

from __future__ import annotations

import numpy as np

from env.observables import NetworkState


def queue_reward(state: NetworkState) -> np.ndarray:
    """Reward locale di ogni incrocio, in [-1, 0]: quota media di corsie occupata da veicoli fermi.

    La somma nel tempo dei veicoli fermi è il tempo totale di attesa: massimizzare il ritorno
    (non scontato) equivale quindi a minimizzare l'attesa sulle corsie in ingresso all'incrocio.
    """
    occupied = state.mean_queue.sum(axis=1) / state.capacity.sum(axis=1)
    return -np.minimum(occupied, 1.0)
