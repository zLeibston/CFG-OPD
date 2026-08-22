"""Project-wide train/eval command router."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="CFG-OPD project entrypoint")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train"); train.add_argument("args", nargs=argparse.REMAINDER)
    evaluate = commands.add_parser("eval"); evaluate.add_argument("args", nargs=argparse.REMAINDER)
    parsed = parser.parse_args()
    # Training is the native VERL/Hydra entrypoint.  The old ``run_train``
    # adapter remains importable for unit tests and external trainer swaps.
    if parsed.command == "train":
        root = Path(__file__).resolve().parent
        command = [
            sys.executable, "-m", "train.verl_entry",
            "--config-path", str(root / "train" / "configs"),
            "--config-name", "verl_cfg_opd", *parsed.args,
        ]
    else:
        command = [sys.executable, "-m", "eval.run_bench", *parsed.args]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
