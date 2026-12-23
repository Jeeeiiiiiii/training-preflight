"""A toy training job: check the settings, reserve the (pretend) GPUs, train, release.

    python -m preflight.train configs/fixed-prompt.toml            check and train
    python -m preflight.train --check configs/*.toml               check only, for CI (the * also works on Windows)

Exit codes: 0 fine, 2 the settings are wrong and nothing was reserved.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from .config import Config, ConfigError, load


class Gpus:
    """Stands in for the expensive part. Counts reservations, so a test can prove there were none."""
    reserved = 0

    def __init__(self, n: int):
        self.n = n

    def __enter__(self):
        Gpus.reserved += 1
        print(f"reserved {self.n} GPU(s) (pretend)")

    def __exit__(self, *_):
        print("released")


def prompt_for(cfg: Config, record: dict) -> str:
    return record["prompt"] if cfg.data.prompt_source == "task" else cfg.data.instruction


def train(cfg: Config) -> float:
    """Fit y = 2x + 1 by gradient descent. Returns the final error."""
    rng = random.Random(cfg.training.seed)
    w = b = 0.0
    for step in range(cfg.training.steps):
        rate = cfg.training.learning_rate * min(1.0, (step + 1) / (cfg.training.warmup_steps + 1))
        xs = [rng.uniform(-1, 1) for _ in range(cfg.training.batch_size)]
        errors = [(w * x + b) - (2 * x + 1) for x in xs]
        w -= rate * 2 * sum(e * x for e, x in zip(errors, xs)) / len(xs)
        b -= rate * 2 * sum(errors) / len(xs)
    return abs(w - 2) + abs(b - 1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="preflight.train")
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("--check", action="store_true", help="only check the settings")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):     # a prompt in Japanese must not crash the job on a Windows console
        sys.stdout.reconfigure(errors="backslashreplace")
    files = []
    for path in a.configs:                     # PowerShell passes configs/*.toml on as it is
        files += (sorted(path.parent.glob(path.name)) or [path]) if "*" in path.name else [path]
    good, bad = [], 0
    for path in files:                         # check all of them before starting any
        try:
            good.append(load(path))
            print(f"OK    {path.name}")
        except ConfigError as e:
            bad += 1
            print(f"FAIL  {path.name}" + "".join(f"\n      - {x}" for x in e.problems))
    if bad:
        print("nothing was reserved")
        return 2
    if not a.check:
        for cfg in good:
            with Gpus(cfg.training.gpus):
                print(f"{cfg.name}: prompt {prompt_for(cfg, {'prompt': 'from the dataset'})!r}, final error {train(cfg):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
