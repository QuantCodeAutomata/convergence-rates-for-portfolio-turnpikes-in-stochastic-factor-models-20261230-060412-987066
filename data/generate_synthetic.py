"""Synthetic data of the experiments: Brownian increments for the Monte Carlo paths."""

from collections.abc import Iterator

import numpy as np


def antithetic_increments(
    seed: int, n_paths: int, n_steps: int, dt: float
) -> Iterator[np.ndarray]:
    """Yield Brownian increments step by step with antithetic pairs.

    Path ``i`` and path ``i + n_paths // 2`` receive opposite increments.  The
    same ``seed`` reproduces the same increments, which gives common random
    numbers across investors, parameters and factor starting points.

    Args:
        seed: seed of the PCG64 generator.
        n_paths: number of paths (even).
        n_steps: number of time steps.
        dt: time step in years.

    Yields:
        Arrays of shape ``(n_paths,)`` with N(0, dt) increments.
    """
    if n_paths <= 0 or n_paths % 2:
        raise ValueError("n_paths must be a positive even number")
    if n_steps < 0 or dt <= 0:
        raise ValueError("n_steps must be non-negative and dt positive")
    generator = np.random.default_rng(seed)
    scale = np.sqrt(dt)
    half = n_paths // 2
    for _ in range(n_steps):
        draw = generator.standard_normal(half) * scale
        yield np.concatenate([draw, -draw])
