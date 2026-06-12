"""End-to-end orchestrator for the CEBRA + classifier sleep-staging pipeline.

Run from the repo root::

    python -m Cebra_shhs.pipeline.run
    python -m Cebra_shhs.pipeline.run --config path/to/config.txt

All knobs live in ``pipeline/config.txt`` (loaded by ``pipeline/config.py``).
"""

from __future__ import annotations

import argparse
import os

from .classification import run_classification
from .config import load_config
from .latent_space import run_latent_space
from ..utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.txt"),
        help="Path to the INI-style config file (default: pipeline/config.txt).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    logger.info("[run] starting pipeline with config: %s", config)

    latent = run_latent_space(config)

    metrics = run_classification(
        emb_train=latent["emb_inner"],
        y_train=latent["y_inner"],
        emb_test=latent["emb_test"],
        y_test=latent["y_test"],
        config=config,
        sids_train=latent["sids_inner"],
        emb_val=latent["emb_val"],
        y_val=latent["y_val"],
        sids_val=latent["sids_val"],
    )

    logger.info(
        "[run] DONE. accuracy=%.4f balanced=%.4f kappa=%.4f",
        metrics["accuracy"], metrics["balanced_accuracy"], metrics["cohen_kappa"],
    )


if __name__ == "__main__":
    main()
