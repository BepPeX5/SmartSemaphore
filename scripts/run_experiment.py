"""Valuta uno o più controller sugli stessi episodi, in parallelo.

    python -m scripts.run_experiment --name baselines --split test --episodes 20
    python -m scripts.run_experiment --name imprevisti --conditions incident rain

Con `--log-episodes` salva anche gli episodi completi: è così che si crea il dataset per l'LSTM.

    python -m scripts.run_experiment --name dataset_train --split train --episodes 100 \
        --scenarios normal rush --log-episodes

Scrive in runs/<name>/: results.csv (una riga per episodio), summary.md, manifest.json, episodes/.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from env.conditions import CONDITIONS
from env.config import DEFAULT_CONFIG, ROOT, load_config
from env.logging import EpisodeLogger, run_metadata
from env.network import build_network
from env.traffic_env import TrafficEnv
from env.traffic_generation import SCENARIOS, SPLIT_OFFSETS, episode_seed
from evaluation.baselines import make_controller
from evaluation.metrics import summarize, to_markdown
from evaluation.rollout import run_episode


class Job(NamedTuple):
    config_path: str
    controller: str
    scenario: str
    condition: str
    split: str
    seed: int
    episodes_dir: str | None
    metadata: dict


def run_job(job: Job) -> dict:
    env = TrafficEnv(load_config(job.config_path))
    logger = EpisodeLogger() if job.episodes_dir else None
    controller = make_controller(job.controller)
    metrics = run_episode(env, controller, job.scenario, job.seed, logger, job.condition)
    row = {
        "scenario": job.scenario,
        "condition": job.condition,
        "controller": job.controller,
        "split": job.split,
        "seed": job.seed,
        **metrics,
    }
    if logger is not None:
        family = job.scenario if job.condition == "none" else f"{job.scenario}_{job.condition}"
        episode_id = f"{family}_{job.controller.replace(':', '_')}_{job.seed}"
        logger.save(Path(job.episodes_dir), episode_id, {**row, "run": job.metadata})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="cartella di output in runs/")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--controllers", nargs="+", default=["fixed_time", "max_pressure"])
    parser.add_argument("--scenarios", nargs="+", default=None, choices=SCENARIOS)
    parser.add_argument("--conditions", nargs="+", default=["none"], choices=CONDITIONS)
    parser.add_argument("--split", default="val", choices=SPLIT_OFFSETS)
    parser.add_argument("--episodes", type=int, default=10, help="episodi per scenario")
    parser.add_argument("--log-episodes", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # su Windows l'output rediretto non è UTF-8
    scenarios = args.scenarios or [s for s in SCENARIOS if s != "unseen" or args.split == "test"]

    out = ROOT / "runs" / args.name
    if (out / "results.csv").exists():
        parser.error(f"{out} contiene già risultati: scegliere un altro --name")
    out.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    for pedestrians in {condition == "pedestrians" for condition in args.conditions}:
        build_network(config.network, pedestrians=pedestrians)
    metadata = run_metadata(config)
    jobs = [
        Job(
            args.config,
            controller,
            scenario,
            condition,
            args.split,
            episode_seed(args.split, index, scenario),
            str(out / "episodes") if args.log_episodes else None,
            metadata,
        )
        for scenario in scenarios
        for condition in args.conditions
        for controller in args.controllers
        for index in range(args.episodes)
    ]
    # "spawn" ovunque: libsumo ha stato globale e non sopravvive a un fork.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        results = pd.DataFrame(pool.map(run_job, jobs, chunksize=2))

    summary = to_markdown(summarize(results))
    results.to_csv(out / "results.csv", index=False, float_format="%.4f", lineterminator="\n")
    (out / "summary.md").write_text(summary, encoding="utf-8")
    manifest = {
        **{k: v for k, v in vars(args).items() if k not in ("config", "workers")},
        "scenarios": scenarios,
        "config": Path(args.config).name,
        **metadata,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(summary)
    print(f"Salvato in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
