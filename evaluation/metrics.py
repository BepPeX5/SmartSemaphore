"""Aggregazione dei risultati di più episodi."""

from __future__ import annotations

import pandas as pd

HEADLINE_METRICS = {
    "mean_delay_s": "Ritardo medio (s)",
    "p95_delay_s": "Ritardo p95 (s)",
    "mean_waiting_s": "Attesa media (s)",
    "mean_queue_veh": "Coda media (veicoli)",
    "unfinished_veh": "Non serviti a fine episodio",
}


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Media e deviazione standard fra episodi, per scenario, condizione e controller."""
    grouped = results.groupby(["scenario", "condition", "controller"], sort=False)
    return grouped[list(HEADLINE_METRICS)].agg(["mean", "std"])


def to_markdown(summary: pd.DataFrame) -> str:
    """Tabella pronta per i documenti: nessun numero va mai ricopiato a mano."""
    lines = [
        "| Scenario | Condizione | Controller | " + " | ".join(HEADLINE_METRICS.values()) + " |",
        "|---|---|---|" + "---:|" * len(HEADLINE_METRICS),
    ]
    for (scenario, condition, controller), row in summary.iterrows():
        cells = [f"{row[m, 'mean']:.1f} ± {row[m, 'std']:.1f}" for m in HEADLINE_METRICS]
        lines.append(f"| {scenario} | {condition} | {controller} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
