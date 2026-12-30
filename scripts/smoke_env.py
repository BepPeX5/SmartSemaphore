"""Controllo rapido dell'installazione, e demo visiva con --gui.

python -m scripts.smoke_env
python -m scripts.smoke_env --gui --controller max_pressure --scenario rush
"""

from __future__ import annotations

import argparse
import time

import libsumo

from env.conditions import CONDITIONS
from env.config import DEFAULT_CONFIG, load_config
from env.traffic_env import TrafficEnv
from env.traffic_generation import SCENARIOS
from evaluation.baselines import make_controller
from evaluation.rollout import run_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--controller", default="max_pressure")
    parser.add_argument("--scenario", default="normal", choices=SCENARIOS)
    parser.add_argument("--condition", default="none", choices=CONDITIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gui", action="store_true", help="apre sumo-gui (rallentato)")
    args = parser.parse_args()

    print(f"SUMO      {libsumo.getVersion()[1]}")
    try:
        import torch

        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "solo CPU"
        print(f"PyTorch   {torch.__version__} ({device})")
    except ImportError:
        print("PyTorch   non installato (serve solo per agents_rl e predictor_rnn)")

    env = TrafficEnv(load_config(args.config), gui=args.gui)
    start = time.perf_counter()
    controller = make_controller(args.controller)
    metrics = run_episode(env, controller, args.scenario, args.seed, condition=args.condition)
    print(f"Episodio  {args.controller} / {args.scenario} in {time.perf_counter() - start:.1f} s")
    for name, value in metrics.items():
        print(f"  {name:<20} {value:10.1f}")
    print("OK")


if __name__ == "__main__":
    main()
