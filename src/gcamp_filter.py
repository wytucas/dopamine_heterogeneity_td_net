"""Slow Fluorescence Sensor Convolution Filter (GCaMP / GRAB_DA2m)."""

import numpy as np


def make_gcamp_kernel(
    dt: float = 0.1,
    tau_rise: float = 0.12,
    tau_decay: float = 0.65,
    duration: float = 2.5,
) -> np.ndarray:
    """Create a normalized causal bi-exponential fluorescence kernel."""
    t = np.arange(0.0, duration, dt)
    kernel = (1.0 - np.exp(-t / max(tau_rise, 1e-4))) * np.exp(-t / max(tau_decay, 1e-4))
    kernel = np.maximum(kernel, 0.0)
    if kernel.sum() > 0:
        kernel = kernel / kernel.sum()
    return kernel.astype(np.float32)


def convolve_td_signals(td_signals: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve TD error signals along the last (time) axis with a causal kernel."""
    orig_shape = td_signals.shape
    flat = td_signals.reshape(-1, orig_shape[-1])
    T = orig_shape[-1]
    out = np.zeros_like(flat, dtype=np.float32)
    for i in range(flat.shape[0]):
        out[i] = np.convolve(flat[i], kernel, mode="full")[:T]
    return out.reshape(orig_shape)
