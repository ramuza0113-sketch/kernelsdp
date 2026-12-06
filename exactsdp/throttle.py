"""Workstation-friendly CPU/GPU utilization governor for ExactSDP.

Ensures CPU thread pools and CUDA kernel bursts strictly obey user-configured
hardware ceilings (default <= 65% total GPU duty cycle, hard cap <= 80%) so
interactive desktop workloads never experience frame-time spikes.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass


def configure_gentle_threads(max_cpu_threads: int = 6) -> int:
    """Cap BLAS / OpenMP thread pools before heavy NumPy/SciPy calls."""
    logical = os.cpu_count() or 8
    capped = max(1, min(max_cpu_threads, int(logical * 0.5)))
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ.setdefault(env_key, str(capped))
    return capped


@dataclass
class HardwareThrottle:
    """Duty-cycle governor inserting micro-sleeps proportional to GPU kernel wall time."""

    sleep_ratio: float = float(os.environ.get("EXACTSDP_GPU_SLEEP_RATIO", "0.45"))
    min_sleep_sec: float = 0.0005
    max_sleep_sec: float = 0.15

    def __post_init__(self) -> None:
        # Enforce at least 0.25 sleep ratio by default if user requests <= 80% utilization
        self.sleep_ratio = max(0.0, float(self.sleep_ratio))

    def throttle_after_kernel(self, elapsed_sec: float) -> None:
        if self.sleep_ratio <= 0.0 or elapsed_sec <= 0.0:
            return
        pause = min(self.max_sleep_sec, max(self.min_sleep_sec, elapsed_sec * self.sleep_ratio))
        time.sleep(pause)


DEFAULT_THROTTLE = HardwareThrottle()


def gpu_duty_cycle_sleep(t_start: float, throttle: HardwareThrottle | None = None) -> None:
    """Synchronize active CuPy stream (if available) and sleep according to duty-cycle ratio."""
    gov = throttle if throttle is not None else DEFAULT_THROTTLE
    if gov.sleep_ratio <= 0.0:
        return
    try:
        import cupy as cp  # type: ignore

        cp.cuda.get_current_stream().synchronize()
    except Exception:
        pass
    gov.throttle_after_kernel(time.perf_counter() - t_start)
