#!/usr/bin/env python3
"""Device and environment check for UWM."""

from __future__ import annotations

import os
import sys

# Crucial: enable x64 before any JAX computations/arrays
import jax
jax.config.update("jax_enable_x64", True)

import diffrax
import equinox
import numpy as np


def main() -> int:
    print("=" * 60)
    print("UWM Environment & Device Check")
    print("=" * 60)
    print(f"Python:       {sys.version.split()[0]}")
    print(f"JAX:          {jax.__version__}")
    print(f"JAX x64:      {jax.config.jax_enable_x64}")
    print(f"Equinox:      {equinox.__version__}")
    print(f"Diffrax:      {diffrax.__version__}")
    print(f"NumPy:        {np.__version__}")

    devices = jax.devices()
    print(f"Available Devices ({len(devices)}): {devices}")
    print(f"Default Backend: {jax.default_backend()}")

    # Quick computation check
    x = jax.numpy.array([1.0, 2.0, 3.0], dtype=jax.numpy.float64)
    assert x.dtype == jax.numpy.float64, "x64 is not enabled properly!"
    y = jax.numpy.sum(x**2)
    assert float(y) == 14.0

    print("=" * 60)
    print("device_check PASSED")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
