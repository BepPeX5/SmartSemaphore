"""Tipi scambiati fra ambiente, predittore (Studente B) e agenti RL (Studente A).

È il contratto descritto in docs/INTERFACES.md: ogni modifica richiede l'ok di entrambi.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrafficHistory:
    """Arrivi osservati fino all'istante decisionale t. Non contiene mai informazioni dopo t."""

    timestamps: np.ndarray  # [T] secondi, fine di ogni intervallo; l'ultimo è t
    incoming_counts: np.ndarray  # [T, incroci, 8] veicoli per intervallo, non normalizzati
    valid_mask: np.ndarray  # stessa shape, bool; False = padding prima dell'inizio episodio

    def __post_init__(self) -> None:
        if self.incoming_counts.ndim != 3:
            raise ValueError("incoming_counts deve avere shape [T, incroci, corsie]")
        if self.valid_mask.shape != self.incoming_counts.shape or self.valid_mask.dtype != bool:
            raise ValueError("valid_mask deve essere bool con la stessa shape di incoming_counts")
        if self.timestamps.shape != (len(self.incoming_counts),):
            raise ValueError("timestamps deve avere shape [T]")
        if len(self.timestamps) > 1 and not np.all(np.diff(self.timestamps) > 0):
            raise ValueError("timestamps deve essere strettamente crescente")


@dataclass(frozen=True)
class TrafficForecast:
    """Arrivi previsti negli H intervalli dopo t."""

    predicted_arrivals: np.ndarray  # [H, incroci, 8] veicoli per intervallo, finiti e >= 0
    horizon_steps: int
    interval_seconds: int
    model_version: str

    def __post_init__(self) -> None:
        values = self.predicted_arrivals
        if values.ndim != 3 or len(values) != self.horizon_steps:
            raise ValueError("predicted_arrivals deve avere shape [horizon_steps, incroci, corsie]")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("predicted_arrivals deve contenere solo valori finiti e >= 0")


Forecaster = Callable[[TrafficHistory], TrafficForecast]


def persistence_forecaster(
    horizon_steps: int, interval_seconds: int, window: int = 30
) -> Forecaster:
    """Previsione ingenua: il futuro è uguale alla media degli ultimi `window` intervalli validi.

    Serve a due cose: stub deterministico per sviluppare l'ibrido senza LSTM e baseline che
    l'LSTM deve battere.
    """

    def predict(history: TrafficHistory) -> TrafficForecast:
        counts = history.incoming_counts[-window:]
        valid = history.valid_mask[-window:]
        mean = (counts * valid).sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
        return TrafficForecast(
            predicted_arrivals=np.repeat(mean[None], horizon_steps, axis=0).astype(np.float32),
            horizon_steps=horizon_steps,
            interval_seconds=interval_seconds,
            model_version=f"persistence-w{window}",
        )

    return predict
