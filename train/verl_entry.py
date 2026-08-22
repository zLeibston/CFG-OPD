"""Native VERL entrypoint; imports CFG-OPD extensions before Hydra starts."""
from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    # Make relative model/data paths independent of the caller's directory.
    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)
    os.environ.setdefault("VERL_ROOT", str(project_root / "third_party" / "verl"))
    # Registration side effects must happen before VERL validates loss_mode.
    import train.trainers.cfg_opd_distillation  # noqa: F401
    from verl.trainer.main_ppo import main as verl_main
    verl_main()


if __name__ == "__main__":
    main()
