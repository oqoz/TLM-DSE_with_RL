from __future__ import annotations

import argparse
import logging
from pathlib import Path

from core_placement_reinforce.run.run_configuration import default_config_path
from core_placement_reinforce.run.run_orchestration import run_from_config_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL placement for Layer Group A.")
    parser.add_argument(
        "--config",
        "-c",
        default=str(default_config_path()),
        help="YAML config file (default: config.yaml at the repository root).",
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run_from_config_path(Path(str(arguments.config)).resolve())
